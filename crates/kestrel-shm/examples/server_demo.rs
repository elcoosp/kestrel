/// Server process: sets up shared memory and serves one UDS handshake,
/// then reads lines from the accepted client until `quit` or EOF.
use std::io::{self, BufRead, BufReader};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixListener;

const SOCKET_PATH: &str = "/tmp/kestrel-uds.sock";

#[allow(clippy::cast_ptr_alignment)] // SHM mmap base is page-aligned (>=4096)
fn main() -> io::Result<()> {
    println!("=== kestrel-shm Server ===\n");

    let ps = kestrel_shm::transport::detect_page_size();
    println!("1. Page size: {ps} bytes");

    println!(
        "\n2. Creating shared memory ({} bytes in 1 mapping)...",
        kestrel_shm::transport::TOTAL_SHM_BYTES
    );
    let shm_set = kestrel_shm::transport::create_and_unlink()
        .map_err(|e| io::Error::new(e.kind(), format!("shm_create failed: {e}")))?;
    println!("   Mapped {} bytes", shm_set.total_bytes());

    // Ring header and slots inside the SAME mapping (previously slots came
    // from a private heap buffer, so no other process could ever see them).
    let slot_count = 4096usize;
    let slot_bytes = u32::try_from(std::mem::size_of::<kestrel_shm::ring::A2eSlot>()).unwrap();
    let header = unsafe { &mut *shm_set.ptr().cast::<kestrel_shm::ring::RingHeader>() };
    header.slot_count = u32::try_from(slot_count).unwrap();
    header.slot_bytes = slot_bytes;
    let slots: &mut [kestrel_shm::ring::A2eSlot] = unsafe {
        std::slice::from_raw_parts_mut(
            shm_set.ptr().add(512).cast::<kestrel_shm::ring::A2eSlot>(),
            slot_count,
        )
    };
    let mut ring = kestrel_shm::SpscRing::new_checked(header, slots, slot_count)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("ring setup: {e}")))?;

    let mut pushed = 0u64;
    for i in 0..3u64 {
        ring.try_push(kestrel_shm::ring::A2eSlot {
            tag: 0,
            flags: 0,
            seq: i,
            payload: [i; 6],
        })
        .map_err(|_| io::Error::other("ring push failed"))?;
        pushed += 1;
    }
    println!("   Ring buffer initialized with {pushed} items pushed");

    // Remove a stale socket from a previous run before binding.
    let _ = std::fs::remove_file(SOCKET_PATH);
    println!("\n3. Waiting for UDS handshake on {SOCKET_PATH}...");
    let listener = UnixListener::bind(SOCKET_PATH)?;
    let (socket, _) = listener.accept()?;
    println!("   Client connected");

    println!("\n4. Performing UDS Hello/Ack handshake (server side)...");
    kestrel_shm::transport::uds_server_hello(socket.as_raw_fd())
        .map_err(|e| io::Error::new(e.kind(), format!("handshake failed: {e}")))?;
    println!("   Hello/Ack handshake completed");

    println!("\n5. Ready - type 'quit' (client side) to exit");
    let mut reader = BufReader::new(socket);
    let mut line = String::new();
    loop {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break, // EOF: client went away
            Ok(_) => {
                if line.trim() == "quit" {
                    break;
                }
                println!("   client> {}", line.trim());
            }
            Err(e) => return Err(e),
        }
    }
    println!("Server shutting down");
    Ok(())
}
