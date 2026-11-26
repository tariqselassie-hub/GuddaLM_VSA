//! Sliding-Window Temporal Sensor Trajectory Cleanup
//!
//! Keeps a fixed-size sliding window (`VecDeque`) of recent composite sensor
//! frames, encodes the ordered window into a single temporal trajectory
//! hypervector via `encode_positional_sequence`, and matches trajectories
//! against known operating patterns in `CleanupMemory`.
//!
//! Run with:
//!   `cargo run --example 06_sliding_window_sensor_cleanup`

use guddalm_vsa::pack_bits;
use guddalm_vsa::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
struct SensorReading {
    temp_c: f64,
    humidity_pct: f64,
    pressure_hpa: f64,
}

fn encode_frame(
    roles: &mut ItemMemory<HDVector>,
    temp_enc: &ScalarEncoder,
    humidity_enc: &ScalarEncoder,
    pressure_enc: &ScalarEncoder,
    reading: SensorReading,
) -> HDVector {
    let role_temp = roles.get_or_create("temp");
    let role_humidity = roles.get_or_create("humidity");
    let role_pressure = roles.get_or_create("pressure");

    let v_temp = role_temp.bind(&temp_enc.encode(reading.temp_c));
    let v_humidity = role_humidity.bind(&humidity_enc.encode(reading.humidity_pct));
    let v_pressure = role_pressure.bind(&pressure_enc.encode(reading.pressure_hpa));

    v_temp.bundle(&v_humidity).bundle(&v_pressure).binarize()
}

fn encode_window(window: &VecDeque<HDVector>) -> HDVector {
    let frames: Vec<HDVector> = window.iter().cloned().collect();
    encode_positional_sequence(&frames).binarize()
}

fn main() {
    println!("=== GuddaLM VSA: Sliding-Window Trajectory Cleanup Demo ===\n");

    let dim = 10_000;
    let num_levels = ScalarEncoder::DEFAULT_LEVELS;
    let window_size = 4;

    let mut roles: ItemMemory<HDVector> = ItemMemory::new(dim);
    let temp_enc = ScalarEncoder::new(0.0, 60.0, dim, num_levels);
    let humidity_enc = ScalarEncoder::new(0.0, 100.0, dim, num_levels);
    let pressure_enc = ScalarEncoder::new(950.0, 1050.0, dim, num_levels);

    // 1. Build prototype trajectories across 4-step windows
    let runaway_readings = [
        SensorReading { temp_c: 26.0, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 46.0, humidity_pct: 25.0, pressure_hpa: 1006.0 },
    ];

    let nominal_readings = [
        SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.2, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 21.9, humidity_pct: 46.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.1, humidity_pct: 45.0, pressure_hpa: 1013.0 },
    ];

    let cool_down_readings = [
        SensorReading { temp_c: 44.0, humidity_pct: 28.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 37.0, humidity_pct: 33.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 30.0, humidity_pct: 39.0, pressure_hpa: 1011.0 },
        SensorReading { temp_c: 24.0, humidity_pct: 44.0, pressure_hpa: 1013.0 },
    ];

    let mut to_trajectory = |slice: &[SensorReading]| -> HDVector {
        let mut q = VecDeque::with_capacity(window_size);
        for &r in slice {
            q.push_back(encode_frame(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, r));
        }
        encode_window(&q)
    };

    let pattern_names = ["thermal_runaway", "steady_nominal", "rapid_cool_down"];
    let prototypes = vec![
        to_trajectory(&runaway_readings),
        to_trajectory(&nominal_readings),
        to_trajectory(&cool_down_readings),
    ];

    let mut codebook = Codebook::new(prototypes.len(), dim);
    codebook.packed = prototypes.iter().map(pack_bits).collect();
    codebook.weights = prototypes;
    let cleanup = CleanupMemory::new(codebook);

    // 2. Stream incoming readings through a live sliding window
    let live_stream = [
        SensorReading { temp_c: 25.5, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 31.5, humidity_pct: 37.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 38.5, humidity_pct: 32.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 45.0, humidity_pct: 26.0, pressure_hpa: 1006.0 },
    ];

    let mut live_window: VecDeque<HDVector> = VecDeque::with_capacity(window_size);
    for reading in live_stream {
        if live_window.len() == window_size {
            live_window.pop_front();
        }
        live_window.push_back(encode_frame(
            &mut roles,
            &temp_enc,
            &humidity_enc,
            &pressure_enc,
            reading,
        ));
    }

    let live_trajectory = encode_window(&live_window);
    let result = cleanup.cleanup(&live_trajectory);
    let matched_pattern = pattern_names[result.index];

    println!("Matched window trajectory: {matched_pattern} (similarity: {:.4})", result.similarity);
    assert_eq!(matched_pattern, "thermal_runaway");

    println!("\nSliding-window trajectory cleanup demo completed successfully!");
}
