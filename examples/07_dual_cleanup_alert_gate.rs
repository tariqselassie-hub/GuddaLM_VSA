//! Dual-Cleanup Alert Gate (Instant Regime + Temporal Trajectory)
//!
//! Runs two separate associative lookups on each tick—one on the latest
//! composite sensor frame (`frame_mem`) and one on the sliding-window trajectory
//! (`trend_mem`)—and gates alerts on both agreeing above similarity thresholds.
//!
//! Run with:
//!   `cargo run --example 07_dual_cleanup_alert_gate`

use guddalm_vsa::pack_bits;
use guddalm_vsa::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
struct SensorReading {
    temp_c: f64,
    humidity_pct: f64,
    pressure_hpa: f64,
}

#[derive(Debug, PartialEq)]
enum AlertDecision {
    Clear {
        regime: &'static str,
        regime_sim: f64,
        trend: &'static str,
        trend_sim: f64,
    },
    Watch {
        regime: &'static str,
        regime_sim: f64,
        trend: &'static str,
        trend_sim: f64,
        reason: &'static str,
    },
    CriticalAlert {
        regime: &'static str,
        regime_sim: f64,
        trend: &'static str,
        trend_sim: f64,
    },
}

fn encode_frame(
    roles: &mut ItemMemory<HDVector>,
    temp_enc: &ScalarEncoder,
    humidity_enc: &ScalarEncoder,
    pressure_enc: &ScalarEncoder,
    reading: SensorReading,
) -> HDVector {
    let v_temp = roles.get_or_create("temp").bind(&temp_enc.encode(reading.temp_c));
    let v_hum = roles
        .get_or_create("humidity")
        .bind(&humidity_enc.encode(reading.humidity_pct));
    let v_press = roles
        .get_or_create("pressure")
        .bind(&pressure_enc.encode(reading.pressure_hpa));

    v_temp.bundle(&v_hum).bundle(&v_press).binarize()
}

fn encode_window(window: &VecDeque<HDVector>) -> HDVector {
    let frames: Vec<HDVector> = window.iter().cloned().collect();
    encode_positional_sequence(&frames).binarize()
}

fn build_cleanup(prototypes: Vec<HDVector>, dim: usize) -> CleanupMemory {
    let mut codebook = Codebook::new(prototypes.len(), dim);
    codebook.packed = prototypes.iter().map(pack_bits).collect();
    codebook.weights = prototypes;
    CleanupMemory::new(codebook)
}

fn evaluate_alert(
    frame_mem: &CleanupMemory,
    frame_labels: &[&'static str],
    trend_mem: &CleanupMemory,
    trend_labels: &[&'static str],
    frame_vec: &HDVector,
    window_vec: &HDVector,
    min_regime_sim: f64,
    min_trend_sim: f64,
) -> AlertDecision {
    let frame_res = frame_mem.cleanup(frame_vec);
    let trend_res = trend_mem.cleanup(window_vec);

    let regime = frame_labels[frame_res.index];
    let regime_sim = frame_res.similarity;
    let trend = trend_labels[trend_res.index];
    let trend_sim = trend_res.similarity;

    let confident_regime = regime_sim >= min_regime_sim;
    let confident_trend = trend_sim >= min_trend_sim;

    if confident_regime
        && confident_trend
        && regime == "overheating"
        && trend == "thermal_runaway"
    {
        return AlertDecision::CriticalAlert {
            regime,
            regime_sim,
            trend,
            trend_sim,
        };
    }

    if confident_regime && regime == "overheating" {
        return AlertDecision::Watch {
            regime,
            regime_sim,
            trend,
            trend_sim,
            reason: "overheating state active, but trend does not match thermal_runaway",
        };
    }

    if confident_trend && trend == "thermal_runaway" {
        return AlertDecision::Watch {
            regime,
            regime_sim,
            trend,
            trend_sim,
            reason: "thermal_runaway trend detected, but current frame is not yet overheating",
        };
    }

    AlertDecision::Clear {
        regime,
        regime_sim,
        trend,
        trend_sim,
    }
}

fn main() {
    println!("=== GuddaLM VSA: Dual-Cleanup Alert Gate Demo ===\n");

    let dim = 10_000;
    let num_levels = ScalarEncoder::DEFAULT_LEVELS;
    let window_size = 4;

    let mut roles: ItemMemory<HDVector> = ItemMemory::new(dim);
    let temp_enc = ScalarEncoder::new(0.0, 60.0, dim, num_levels);
    let humidity_enc = ScalarEncoder::new(0.0, 100.0, dim, num_levels);
    let pressure_enc = ScalarEncoder::new(950.0, 1050.0, dim, num_levels);

    // 1. Single-frame regime prototypes
    let frame_labels = ["nominal", "overheating"];
    let frame_prototypes = vec![
        encode_frame(
            &mut roles,
            &temp_enc,
            &humidity_enc,
            &pressure_enc,
            SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        ),
        encode_frame(
            &mut roles,
            &temp_enc,
            &humidity_enc,
            &pressure_enc,
            SensorReading { temp_c: 44.0, humidity_pct: 25.0, pressure_hpa: 1008.0 },
        ),
    ];
    let frame_mem = build_cleanup(frame_prototypes, dim);

    // 2. Sliding-window trend prototypes
    let runaway_seq = [
        SensorReading { temp_c: 26.0, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 45.0, humidity_pct: 26.0, pressure_hpa: 1006.0 },
    ];
    let nominal_seq = [
        SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.2, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.1, humidity_pct: 45.0, pressure_hpa: 1013.0 },
    ];

    let mut build_seq_vec = |readings: &[SensorReading]| -> HDVector {
        let mut q = VecDeque::with_capacity(window_size);
        for &r in readings {
            q.push_back(encode_frame(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, r));
        }
        encode_window(&q)
    };

    let trend_labels = ["thermal_runaway", "steady_nominal"];
    let trend_prototypes = vec![
        build_seq_vec(&runaway_seq),
        build_seq_vec(&nominal_seq),
    ];
    let trend_mem = build_cleanup(trend_prototypes, dim);

    // 3. Stream readings and evaluate both memories on every step
    let stream = [
        SensorReading { temp_c: 26.0, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 44.5, humidity_pct: 26.0, pressure_hpa: 1006.0 },
    ];

    let mut window: VecDeque<HDVector> = VecDeque::with_capacity(window_size);
    let mut last_decision = None;
    for reading in stream {
        let frame_vec = encode_frame(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, reading);
        if window.len() == window_size {
            window.pop_front();
        }
        window.push_back(frame_vec.clone());

        if window.len() == window_size {
            let window_vec = encode_window(&window);
            let decision = evaluate_alert(
                &frame_mem,
                &frame_labels,
                &trend_mem,
                &trend_labels,
                &frame_vec,
                &window_vec,
                0.20,
                0.15,
            );
            println!("Decision: {decision:?}");
            last_decision = Some(decision);
        }
    }

    assert!(matches!(
        last_decision,
        Some(AlertDecision::CriticalAlert { regime: "overheating", trend: "thermal_runaway", .. })
    ));

    println!("\nDual-cleanup alert gate demo completed successfully!");
}
