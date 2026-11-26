//! Sensor Telemetry Regime Classification & Cleanup (BSC / BinaryHDVector)
//!
//! Binary Spatter Coding (BSC) counterpart to `05_sensor_state_cleanup`:
//! encodes continuous environmental telemetry with `ScalarEncoder::encode_binary`,
//! binds each reading to a `BinaryHDVector` role via XOR, bundles with majority
//! voting, registers prototypes in `BinaryCleanupMemory`, and queries a drifted
//! reading.
//!
//! Run with:
//!   `cargo run --example 05_sensor_state_cleanup_bsc`

use guddalm_vsa::prelude::*;

fn build_state(
    roles: &mut ItemMemory<BinaryHDVector>,
    temp_enc: &ScalarEncoder,
    humidity_enc: &ScalarEncoder,
    pressure_enc: &ScalarEncoder,
    temp_c: f64,
    humidity_pct: f64,
    pressure_hpa: f64,
) -> BinaryHDVector {
    let role_temp = roles.get_or_create("temp");
    let role_humidity = roles.get_or_create("humidity");
    let role_pressure = roles.get_or_create("pressure");

    // In BSC, binding is bitwise XOR and bundling is majority vote across hypervectors
    let v_temp = role_temp.xor_bind(&temp_enc.encode_binary(temp_c));
    let v_humidity = role_humidity.xor_bind(&humidity_enc.encode_binary(humidity_pct));
    let v_pressure = role_pressure.xor_bind(&pressure_enc.encode_binary(pressure_hpa));

    BinaryHDVector::majority_bundle_all(&[v_temp, v_humidity, v_pressure])
}

fn main() {
    println!("=== GuddaLM VSA: Sensor State Cleanup Demo (BSC) ===\n");

    let dim = 10_000;
    let num_levels = ScalarEncoder::DEFAULT_LEVELS;

    // 1. Binary role symbols and metric scalar encoders
    let mut roles: ItemMemory<BinaryHDVector> = ItemMemory::new(dim);
    let temp_enc = ScalarEncoder::new(0.0, 60.0, dim, num_levels);
    let humidity_enc = ScalarEncoder::new(0.0, 100.0, dim, num_levels);
    let pressure_enc = ScalarEncoder::new(950.0, 1050.0, dim, num_levels);

    // 2. Register prototype operating states in BinaryCleanupMemory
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
    let cleanup = BinaryCleanupMemory::new(prototypes);

    // 3. Query with a drifted reading from the overheating regime
    let observed = build_state(&mut roles, &temp_enc, &humidity_enc, &pressure_enc, 42.5, 28.0, 1009.0);

    let (idx, score, _) = cleanup.cleanup(&observed);
    let matched_regime = regime_names[idx];

    println!("[BSC] Matched regime: {matched_regime} (bipolar similarity: {score:.4})");
    assert_eq!(matched_regime, "server_rack_overheating");

    // 4. Unbind a single channel (XOR is self-inverse in binary space)
    let role_temp = roles.get_or_create("temp");
    let recovered_temp_vec = observed.xor_bind(&role_temp);
    let sim_to_42c = recovered_temp_vec.bipolar_similarity(&temp_enc.encode_binary(42.0));
    let hamming_to_42c = recovered_temp_vec.hamming_similarity(&temp_enc.encode_binary(42.0));
    println!(
        "[BSC] Unbound temp similarity to 42.0 C reference: bipolar={sim_to_42c:.4}, hamming={hamming_to_42c:.4}"
    );
    assert!(sim_to_42c > 0.3);

    println!("\nBSC sensor state cleanup demo completed successfully!");
}
