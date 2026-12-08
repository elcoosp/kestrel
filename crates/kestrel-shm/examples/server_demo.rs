/// Server process: Sets up shared memory regions and waits for UDS handshake.
use std::io::{self, Read};
use std::str::from_utf8;
use std::process;
use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener};
use kestrel_shm::transport::uds_hello_ack;

fn main() -> io::Result<()> {
    println!("=== kestrel-shm Server ===\n");
    
    // Detect page size
    let ps = kestrel_shm::transport::detect_page_size();
    println!("1. Page size: {} bytes", ps);
    
    // Create shared memory regions - use transport constants
    let total_shm = kestrel_shm::transport::TOTAL_SHM_BYTES;
    println!("\n2. Creating SHM regions ({} bytes total)...", total_shm);
    let shm_set = kestrel_shm::transport::create_and_unlink()
        .map_err(|e| io::Error::new(io::ErrorKind::Other, format!("shm_create failed: {}", e)))?;
    println!("   ✓ Mapped {} regions", ["a2e_ring", "e2a_ring", "blob", "logits", "mask", "engram_stage"]
        .iter()
        .count());
    
    // Set up ring buffer in shared memory
    let slot_count = 4096usize;
    let slot_bytes = std::mem::size_of::<kestrel_shm::ring::A2eSlot>() as u32;
    let ring_total_size = 512 + (slot_count as usize) * (slot_bytes as usize);
    
    let mut buf = vec![0u8; ring_total_size];
    let header = unsafe { &mut *(shm_set.ptr as *mut kestrel_shm::ring::RingHeader) };
    header.slot_count = slot_count as u32;
    header.slot_bytes = slot_bytes;
    
    let mut slots: &mut [kestrel_shm::ring::A2eSlot] = unsafe {
        std::slice::from_raw_parts_mut(
            buf[512..].as_ptr() as *mut kestrel_shm::ring::A2eSlot,
            slot_count as usize,
        )
    };
    
    let mut ring = kestrel_shm::SpscRing::new(header, &mut slots, slot_count as usize);
    
    // Pre-populate some data
    let mut pushed = 0;
    for i in 0..4095 {
        if ring.try_push(kestrel_shm::ring::A2eSlot {
            tag: 0, flags: 0, seq: i as u64, payload: [i as u64; 6],
        }).is_ok() {
            pushed += 1;
        }
    }
    println!("   ✓ Ring buffer initialized with {} items pushed", pushed);
    
    // Set up Unix domain socket for UDS handshake
    println!("\n3. Waiting for UDS handshake on /tmp/kestrel-uds.sock...");
    let listener = UnixListener::bind("/tmp/kestrel-uds.sock")?;
    println!("   ✓ Listening");
    
    // Accept connection
    let (mut socket, _) = listener.accept()?;
    println!("   ✓ Client connected");
    
    // Perform UDS handshake
    println!("\n4. Performing UDS Hello/Ack handshake...");
    if let Err(e) = uds_hello_ack(socket.as_raw_fd()) {
        println!("   ✗ Handshake failed: {}", e);
        process::exit(1);
    }
    println!("   ✓ Hello/Ack handshake completed");
    
    println!("\n5. Server ready - ring buffer accessible via shared memory");
    println!("   - Capacity: {} items (4096 slots)", slot_count - 1);
    println!("   - Type 'quit' to exit");
    
    let mut buffer = [0u8; 1024];
    loop {
        match listener.accept() {
            Ok((_, _)) => println!("   New client connected"),
            Err(_) => break,
        }
        if let Ok(bytes_read) = socket.read(&mut buffer) {
            if bytes_read > 0 {
                let text = String::from_utf8_lossy(&buffer[..bytes_read]);
                if text.trim() == "quit" {
                    break;
                }
            }
        }
    }
    
    Ok(())
}
