use hdrhistogram::Histogram;
use mmap_benchmark::{benchmark_utils::BenchmarkThreadPool, BestBidAsk, MmapBenchmark};
use std::time::Duration;

#[test]
fn mmap_sync_exhibits_high_tail_latency() {
    // Setup benchmark and test data
    let benchmark = MmapBenchmark::new().expect("Failed to create benchmark");
    let test_data = BestBidAsk::generate_test_data(256);

    // Create thread pool with 12 readers to simulate load
    let pool = BenchmarkThreadPool::new(&benchmark, 12, &[1000.0])
        .expect("Failed to create thread pool");
    pool.wait_for_setup();
    pool.start_background_reading()
        .expect("Failed to start background readers");

    let mut histogram = Histogram::<u64>::new(3).expect("Failed to create histogram");

    // Collect a modest sample of write latencies
    for i in 0..100 {
        let data = &test_data[i % test_data.len()];
        let write_time = pool.execute_write(data).expect("Write failed");
        histogram
            .record(write_time.as_nanos() as u64)
            .expect("Failed to record latency");
    }

    pool.stop_background_reading()
        .expect("Failed to stop background readers");
    pool.shutdown().expect("Failed to shutdown pool");

    // Calculate 99th percentile latency and assert it's above HFT threshold
    let p99 = Duration::from_nanos(histogram.value_at_percentile(99.0));
    assert!(
        p99 > Duration::from_micros(1000),
        "99th percentile latency {:?} is unexpectedly low",
        p99
    );
}

