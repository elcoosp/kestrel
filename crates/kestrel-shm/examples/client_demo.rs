/// Client process: connects via UDS, performs the client handshake,
/// then verifies the message-kind round-trip.
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;

use kestrel_shm::protocol::{UdsMessage, deserialize_uds_message, serialize_uds_message};
use kestrel_shm::transport;

const SOCKET_PATH: &str = "/tmp/kestrel-uds.sock";

fn main() -> io::Result<()> {
    println!("=== kestrel-shm Client ===\n");

    let ps = transport::detect_page_size();
    println!("1. Page size: {ps} bytes (must match server)");

    println!("\n2. Connecting to server UDS socket...");
    let mut socket = UnixStream::connect(SOCKET_PATH)?;
    println!("   Connected to server");

    println!("\n3. Performing UDS Hello/Ack handshake (client side)...");
    transport::uds_client_hello(socket.as_raw_fd()).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!("handshake failed (is the server running?): {e}"),
        )
    })?;
    println!("   Hello/Ack handshake completed successfully");

    println!("\n4. UDS message serialization round-trip...");
    let ack_bytes = serialize_uds_message(&UdsMessage::HelloAck);
    match deserialize_uds_message(&ack_bytes) {
        Ok(UdsMessage::HelloAck) => println!(
            "   Verified HelloAck round-trip ({} bytes)",
            ack_bytes.len()
        ),
        other => {
            eprintln!("error: HelloAck round-trip failed: {other:?}");
            std::process::exit(1);
        }
    }

    // Tell the server to shut down (best-effort; server also exits on EOF).
    let _ = socket.write_all(b"quit\n");
    println!("\n=== Client complete ===");
    Ok(())
}
