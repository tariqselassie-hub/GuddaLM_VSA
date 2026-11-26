use guddalm_vsa::pack_bits;
use guddalm_vsa::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub struct SensorReading {
    pub temp_c: f64,
    pub humidity_pct: f64,
    pub pressure_hpa: f64,
}

#[derive(Debug, PartialEq)]
pub enum AlertDecision {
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

pub struct SensorEncoders {
    pub roles: ItemMemory<HDVector>,
    pub temp: ScalarEncoder,
    pub humidity: ScalarEncoder,
    pub pressure: ScalarEncoder,
}

impl SensorEncoders {
    pub fn new(dim: usize) -> Self {
        let num_levels = ScalarEncoder::DEFAULT_LEVELS;
        Self {
            roles: ItemMemory::new(dim),
            temp: ScalarEncoder::new(0.0, 60.0, dim, num_levels),
            humidity: ScalarEncoder::new(0.0, 100.0, dim, num_levels),
            pressure: ScalarEncoder::new(950.0, 1050.0, dim, num_levels),
        }
    }

    pub fn encode_frame(&mut self, reading: SensorReading) -> HDVector {
        let v_temp = self
            .roles
            .get_or_create("temp")
            .bind(&self.temp.encode(reading.temp_c));
        let v_hum = self
            .roles
            .get_or_create("humidity")
            .bind(&self.humidity.encode(reading.humidity_pct));
        let v_press = self
            .roles
            .get_or_create("pressure")
            .bind(&self.pressure.encode(reading.pressure_hpa));

        v_temp.bundle(&v_hum).bundle(&v_press).binarize()
    }

    pub fn encode_window(&self, window: &VecDeque<HDVector>) -> HDVector {
        let frames: Vec<HDVector> = window.iter().cloned().collect();
        encode_positional_sequence(&frames).binarize()
    }

    pub fn encode_trajectory(&mut self, readings: &[SensorReading]) -> HDVector {
        let mut q = VecDeque::with_capacity(readings.len());
        for &r in readings {
            q.push_back(self.encode_frame(r));
        }
        self.encode_window(&q)
    }
}

pub fn evaluate_alert(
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

fn build_cleanup(prototypes: Vec<HDVector>, dim: usize) -> CleanupMemory {
    let mut codebook = Codebook::new(prototypes.len(), dim);
    codebook.packed = prototypes.iter().map(pack_bits).collect();
    codebook.weights = prototypes;
    CleanupMemory::new(codebook)
}

struct TestFixture {
    enc: SensorEncoders,
    frame_mem: CleanupMemory,
    frame_labels: [&'static str; 2],
    trend_mem: CleanupMemory,
    trend_labels: [&'static str; 2],
}

impl TestFixture {
    fn new() -> Self {
        let dim = 10_000;
        let mut enc = SensorEncoders::new(dim);

        let frame_labels = ["nominal", "overheating"];
        let frame_prototypes = vec![
            enc.encode_frame(SensorReading {
                temp_c: 22.0,
                humidity_pct: 45.0,
                pressure_hpa: 1013.0,
            }),
            enc.encode_frame(SensorReading {
                temp_c: 45.0,
                humidity_pct: 25.0,
                pressure_hpa: 1007.0,
            }),
        ];
        let frame_mem = build_cleanup(frame_prototypes, dim);

        let runaway_seq = [
            SensorReading { temp_c: 25.0, humidity_pct: 44.0, pressure_hpa: 1012.0 },
            SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
            SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
            SensorReading { temp_c: 45.0, humidity_pct: 25.0, pressure_hpa: 1007.0 },
        ];
        let nominal_seq = [
            SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
            SensorReading { temp_c: 22.1, humidity_pct: 45.0, pressure_hpa: 1013.0 },
            SensorReading { temp_c: 21.9, humidity_pct: 45.0, pressure_hpa: 1013.0 },
            SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        ];

        let trend_labels = ["thermal_runaway", "steady_nominal"];
        let trend_prototypes = vec![
            enc.encode_trajectory(&runaway_seq),
            enc.encode_trajectory(&nominal_seq),
        ];
        let trend_mem = build_cleanup(trend_prototypes, dim);

        Self {
            enc,
            frame_mem,
            frame_labels,
            trend_mem,
            trend_labels,
        }
    }
}

#[test]
fn clear_when_state_and_trend_are_nominal() {
    let mut fx = TestFixture::new();
    let frame = fx.enc.encode_frame(SensorReading {
        temp_c: 22.0,
        humidity_pct: 45.0,
        pressure_hpa: 1013.0,
    });
    let window = fx.enc.encode_trajectory(&[
        SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.1, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 21.9, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
    ]);

    let decision = evaluate_alert(
        &fx.frame_mem,
        &fx.frame_labels,
        &fx.trend_mem,
        &fx.trend_labels,
        &frame,
        &window,
        0.20,
        0.15,
    );

    match decision {
        AlertDecision::Clear { regime, trend, .. } => {
            assert_eq!(regime, "nominal");
            assert_eq!(trend, "steady_nominal");
        }
        other => panic!("expected Clear, got {other:?}"),
    }
}

#[test]
fn watch_when_trend_matches_runaway_but_frame_not_overheating() {
    let mut fx = TestFixture::new();
    let frame = fx.enc.encode_frame(SensorReading {
        temp_c: 28.0,
        humidity_pct: 41.0,
        pressure_hpa: 1011.0,
    });
    let window = fx.enc.encode_trajectory(&[
        SensorReading { temp_c: 25.0, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 45.0, humidity_pct: 25.0, pressure_hpa: 1007.0 },
    ]);

    let decision = evaluate_alert(
        &fx.frame_mem,
        &fx.frame_labels,
        &fx.trend_mem,
        &fx.trend_labels,
        &frame,
        &window,
        0.20,
        0.15,
    );

    match decision {
        AlertDecision::Watch { regime, trend, reason, .. } => {
            assert_eq!(regime, "nominal");
            assert_eq!(trend, "thermal_runaway");
            assert!(reason.contains("not yet overheating"));
        }
        other => panic!("expected Watch for trend-only match, got {other:?}"),
    }
}

#[test]
fn watch_when_frame_overheating_but_trend_not_runaway() {
    let mut fx = TestFixture::new();
    let frame = fx.enc.encode_frame(SensorReading {
        temp_c: 45.0,
        humidity_pct: 25.0,
        pressure_hpa: 1007.0,
    });
    let window = fx.enc.encode_trajectory(&[
        SensorReading { temp_c: 22.0, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 22.1, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 21.9, humidity_pct: 45.0, pressure_hpa: 1013.0 },
        SensorReading { temp_c: 45.0, humidity_pct: 25.0, pressure_hpa: 1007.0 },
    ]);

    let decision = evaluate_alert(
        &fx.frame_mem,
        &fx.frame_labels,
        &fx.trend_mem,
        &fx.trend_labels,
        &frame,
        &window,
        0.20,
        0.15,
    );

    match decision {
        AlertDecision::Watch { regime, trend, reason, .. } => {
            assert_eq!(regime, "overheating");
            assert_ne!(trend, "thermal_runaway");
            assert!(reason.contains("does not match thermal_runaway"));
        }
        other => panic!("expected Watch for regime-only match, got {other:?}"),
    }
}

#[test]
fn critical_alert_when_both_overheating_and_thermal_runaway_align() {
    let mut fx = TestFixture::new();
    let frame = fx.enc.encode_frame(SensorReading {
        temp_c: 44.5,
        humidity_pct: 25.5,
        pressure_hpa: 1007.0,
    });
    let window = fx.enc.encode_trajectory(&[
        SensorReading { temp_c: 25.2, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 44.5, humidity_pct: 25.5, pressure_hpa: 1007.0 },
    ]);

    let decision = evaluate_alert(
        &fx.frame_mem,
        &fx.frame_labels,
        &fx.trend_mem,
        &fx.trend_labels,
        &frame,
        &window,
        0.20,
        0.15,
    );

    match decision {
        AlertDecision::CriticalAlert {
            regime,
            trend,
            regime_sim,
            trend_sim,
        } => {
            assert_eq!(regime, "overheating");
            assert_eq!(trend, "thermal_runaway");
            assert!(regime_sim >= 0.20);
            assert!(trend_sim >= 0.15);
        }
        other => panic!("expected CriticalAlert, got {other:?}"),
    }
}

#[test]
fn high_threshold_suppresses_critical_alert_to_clear() {
    let mut fx = TestFixture::new();
    let frame = fx.enc.encode_frame(SensorReading {
        temp_c: 44.0,
        humidity_pct: 26.0,
        pressure_hpa: 1007.0,
    });
    let window = fx.enc.encode_trajectory(&[
        SensorReading { temp_c: 25.5, humidity_pct: 44.0, pressure_hpa: 1012.0 },
        SensorReading { temp_c: 32.0, humidity_pct: 38.0, pressure_hpa: 1010.0 },
        SensorReading { temp_c: 39.0, humidity_pct: 31.0, pressure_hpa: 1008.0 },
        SensorReading { temp_c: 44.0, humidity_pct: 26.0, pressure_hpa: 1007.0 },
    ]);

    // Unreachable similarity threshold (0.9999) forces low-confidence fallback to Clear
    let decision = evaluate_alert(
        &fx.frame_mem,
        &fx.frame_labels,
        &fx.trend_mem,
        &fx.trend_labels,
        &frame,
        &window,
        0.9999,
        0.9999,
    );

    assert!(matches!(decision, AlertDecision::Clear { .. }));
}
