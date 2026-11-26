//! Sensor Telemetry Regime Classification & Cleanup
//!
//! Encodes continuous environmental telemetry (temperature, humidity, pressure)
//! with `ScalarEncoder`, binds each reading to a role hypervector in `ItemMemory`,
//! bundles them into a composite state hypervector, registers known operating
//! regimes in `CleanupMemory`, and queries a noisy reading to snap back to the
//! closest regime.
//!
//! Run with:
//!   `cargo run --example 05_sensor_state_cleanup`

use guddalm_vsa::pack_bits;
use guddalm_vsa::prelude::*;

fn build_state(
    roles: &mut ItemMemory<HDVector>,
    temp_enc: &ScalarEncoder,
    humidity_enc: &ScalarEncoder,
    pressure_enc: &ScalarEncoder,
    temp_c: f64,
    humidity_pct: f64,
    pressure_hpa: f64,
) -> HDVector {
    let role_temp = roles.get_or_create("temp");
    let role_humidity = roles.get_or_create("humidity");
    let role_pressure = roles.get_or_create("pressure");

    let v_temp = role_temp.bind(&temp_enc.encode(temp_c));
    let v_humidity = role_humidity.bind(&humidity_enc.encode(humidity_pct));
    let v_pressure = role_pressure.bind(&pressure_enc.encode(pressure_hpa));

    v_temp.bundle(&v_humidity).bundle(&v_pressure).binarize()
}

fn main() {
    println!("=== GuddaLM VSA: Sensor State Cleanup Demo ===\n");

    let dim = 10_000;
    let num_levels = ScalarEncoder::DEFAULT_LEVELS;

    // 1. Role symbols and metric scalar encoders
    let mut roles: ItemMemory<HDVector> = ItemMemory::new(dim);
    let temp_enc = ScalarEncoder::new(0.0, 60.0, dim, num_levels);
    let humidity_enc = ScalarEncoder::new(0.0, 100.0, dim, num_levels);
    let pressure_enc = ScalarEncoder::new(950.0, 1050.0, dim, num_levels);

    // 2. Register prototype operating states in CleanupMemory
    let regime_names = [
        "server_rack_nominal",
        "server_rack_overheating",
        "humid_condensation_risk",
    ];
    let prototypes = vec![
        build_state(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, 22.0, 45.0, 1013.0),
        build_state(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, 44.0, 25.0, 1008.0),
        build_state(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, 19.0, 88.0, 998.0),
    ];

    let mut codebook = Codebook::new(prototypes.len(), dim);
    codebook.packed = prototypes.iter().map(pack_bits).collect();
    codebook.weights = prototypes;
    let cleanup = CleanupMemory::new(codebook);

    // 3. Encode a new observation with slight drift from the overheating regime
    let observed = build_state(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, 42.5, 28.0, 1009.0);

    let result = cleanup.cleanup(&observed);
    let matched_regime = regime_names[result.index];

    println!("Matched regime: {matched_regime} (similarity: {:.4})", result.similarity);
    assert_eq!(matched_regime, "server_rack_overheating");

    // 4. Inspect a specific channel from the composite state
    let role_temp = roles.get_or_create("temp");
    let recovered_temp_vec = observed.unbind(&role_temp);
    let sim_to_42c = recovered_temp_vec.cosine_similarity(&temp_enc.encode(42.0));
    println!("Unbound temp similarity to 42.0 C reference: {sim_to_42c:.4}");
    assert!(sim_to_42c > 0.3);

    println!("\nSensor state cleanup demo completed successfully!");
}
