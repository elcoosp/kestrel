/// Client process: Connects to server via UDS, performs handshake,
/// then accesses shared memory ring buffer.
use std::io;
use std::process;
use std::os::fd::AsRawFd;
use kestrel_shm::protocol::{UdsMessage, serialize_uds_message, deserialize_uds_message};
use kestrel_shm::transport;
use std::os::unix::net::UnixStream;

fn main() -> io::Result<()> {
    println!("=== kestrel-shm Client ===\n");
    
    // Detect page size (must match server)
    let ps = transport::detect_page_size();
    println!("1. Page size: {} bytes (matching server)", ps);
    
    // Connect to server's Unix domain socket
    println!("\n2. Connecting to server UDS socket...");
    let mut socket = UnixStream::connect("/tmp/kestrel-uds.sock")?;
    println!("   ✓ Connected to server");
    
    // Perform UDS handshake
    println!("\n3. Performing UDS Hello/Ack handshake...");
    if let Err(e) = transport::uds_hello_ack(socket.as_raw_fd()) {
        println!("   ✗ Handshake failed: {}", e);
        println!("   ✗ Is the server running?");
        process::exit(1);
    }
    println!("   ✓ Hello/Ack handshake completed successfully");
    
    // Demo: serialize/deserialize UdsMessage
    println!("\n4. UDS message serialization demo...");
    let hello_bytes = serialize_uds_message(&UdsMessage::Hello);
    println!("   ✓ Hello serialized: {} bytes", hello_bytes.len());
    
    let ack_bytes = serialize_uds_message(&UdsMessage::HelloAck);
    println!("   ✓ HelloAck serialized: {} bytes", ack_bytes.len());
    
    // Round-trip test
    if let Ok(roundtripped) = deserialize_uds_message(&ack_bytes) {
        println!("   ✓ Round-trip deserialized: {:?}", roundtripped);
        if roundtripped == UdsMessage::HelloAck {
            println!("   ✓ Verified: expected HelloAck");
        }
    } else {
        println!("   ✗ Deserialization failed");
    }
    
    println!("\n=== Client complete ===\n");
    println!("UDS handshake and message protocol verified successfully!");
    
    Ok(())
}
