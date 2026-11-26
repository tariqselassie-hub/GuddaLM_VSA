use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use guddalm_vsa::pack_bits;
use guddalm_vsa::prelude::*;

const DIM: usize = 4096;
const CODEBOOK_SIZE: usize = 64;

fn build_items<V: DeterministicSymbol>(dim: usize, count: usize) -> Vec<V> {
    let mut mem: ItemMemory<V> = ItemMemory::new(dim);
    (0..count)
        .map(|i| mem.get_or_create(&format!("sym_{i}")))
        .collect()
}

fn build_item_memory<V: DeterministicSymbol>(items: &[V]) -> ItemMemory<V> {
    let mut mem: ItemMemory<V> = ItemMemory::new(DIM);
    for (idx, vec) in items.iter().enumerate() {
        mem.insert(format!("sym_{idx}"), vec.clone());
    }
    mem
}

fn bench_bind_for_type<V: DeterministicSymbol>(c: &mut Criterion, arch_name: &str) {
    let items = build_items::<V>(DIM, 2);
    let a = &items[0];
    let b = &items[1];

    c.bench_with_input(BenchmarkId::new("bind", arch_name), &arch_name, |bencher, _| {
        bencher.iter(|| {
            let bound = black_box(a).bind(black_box(b));
            black_box(bound);
        });
    });
}

fn bench_bundle_for_type<V: DeterministicSymbol>(c: &mut Criterion, arch_name: &str) {
    let items = build_items::<V>(DIM, 3);
    let a = &items[0];
    let b = &items[1];
    let c_vec = &items[2];

    c.bench_with_input(BenchmarkId::new("bundle_3", arch_name), &arch_name, |bencher, _| {
        bencher.iter(|| {
            let bundled = black_box(a).bundle(black_box(b)).bundle(black_box(c_vec));
            black_box(bundled);
        });
    });
}

fn bench_item_cleanup_for_type<V: DeterministicSymbol + Sync>(c: &mut Criterion, arch_name: &str) {
    let items = build_items::<V>(DIM, CODEBOOK_SIZE);
    let mem = build_item_memory(&items);
    let query = items[CODEBOOK_SIZE / 2].clone();

    c.bench_with_input(
        BenchmarkId::new("item_memory_cleanup_64", arch_name),
        &arch_name,
        |bencher, _| {
            bencher.iter(|| {
                let res = mem.cleanup(black_box(&query));
                black_box(res);
            });
        },
    );
}

fn bench_dedicated_cleanup(c: &mut Criterion) {
    // MAP CleanupMemory (packed XNOR-popcount)
    let map_items = build_items::<HDVector>(DIM, CODEBOOK_SIZE);
    let mut codebook = Codebook::new(CODEBOOK_SIZE, DIM);
    codebook.packed = map_items.iter().map(pack_bits).collect();
    codebook.weights = map_items.clone();
    let map_cleanup = CleanupMemory::new(codebook);
    let map_query = map_items[CODEBOOK_SIZE / 2].clone();
    c.bench_function("cleanup_memory_64/HDVector_MAP", |bencher| {
        bencher.iter(|| black_box(map_cleanup.cleanup(black_box(&map_query))));
    });

    // BSC BinaryCleanupMemory (AVX2 / [u64; 64] XNOR-popcount)
    let bsc_items = build_items::<BinaryHDVector>(DIM, CODEBOOK_SIZE);
    let bsc_query = bsc_items[CODEBOOK_SIZE / 2].clone();
    let bsc_cleanup = BinaryCleanupMemory::new(bsc_items);
    c.bench_function("cleanup_memory_64/BinaryHDVector_BSC", |bencher| {
        bencher.iter(|| black_box(bsc_cleanup.cleanup(black_box(&bsc_query))));
    });

    // FHRR FhrrCleanupMemory
    let fhrr_items = build_items::<FHRRVector>(DIM, CODEBOOK_SIZE);
    let fhrr_query = fhrr_items[CODEBOOK_SIZE / 2].clone();
    let fhrr_cleanup = FhrrCleanupMemory::new(fhrr_items);
    c.bench_function("cleanup_memory_64/FHRRVector", |bencher| {
        bencher.iter(|| black_box(fhrr_cleanup.cleanup(black_box(&fhrr_query))));
    });
}

fn bench_all_architectures(c: &mut Criterion) {
    bench_bind_for_type::<HDVector>(c, "HDVector_MAP");
    bench_bind_for_type::<BinaryHDVector>(c, "BinaryHDVector_BSC");
    bench_bind_for_type::<FHRRVector>(c, "FHRRVector");
    bench_bind_for_type::<GHRRVector>(c, "GHRRVector");

    bench_bundle_for_type::<HDVector>(c, "HDVector_MAP");
    bench_bundle_for_type::<BinaryHDVector>(c, "BinaryHDVector_BSC");
    bench_bundle_for_type::<FHRRVector>(c, "FHRRVector");
    bench_bundle_for_type::<GHRRVector>(c, "GHRRVector");

    bench_item_cleanup_for_type::<HDVector>(c, "HDVector_MAP");
    bench_item_cleanup_for_type::<BinaryHDVector>(c, "BinaryHDVector_BSC");
    bench_item_cleanup_for_type::<FHRRVector>(c, "FHRRVector");
    bench_item_cleanup_for_type::<GHRRVector>(c, "GHRRVector");

    bench_dedicated_cleanup(c);
}

criterion_group!(benches, bench_all_architectures);
criterion_main!(benches);
