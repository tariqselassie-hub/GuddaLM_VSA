// Copyright (C) 2025 guddalm_vsa contributors.
// SPDX-License-Identifier: AGPL-3.0
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.
use crate::hdc::fhrr::FHRRVector;
/// Cleanup Memory — auto-associative nearest-neighbor search for HD vectors.
///
/// A cleanup memory stores a set of prototype hypervectors and, given a
/// noisy or degraded query, retrieves the closest prototype. This is the
/// core of **auto-associative memory** in VSA systems:
///
///   `cleanup(noisy_vector) → prototype_vector`
///
/// The cleanup operation is used ubiquitously throughout VSA pipelines:
/// - After binding/unbinding to remove noise from imperfect inversion
/// - After bundling to resolve superposition interference
/// - At the output of resonator networks to discretize estimates
/// - As the final readout step in HD computing classifiers
///
/// This implementation supports multiple similarity metrics and uses
/// bit-packed similarity (XNOR-popcount) when the stored vectors are
/// binary, falling back to cosine similarity for real-valued vectors.
use crate::hdc::quantize::{wordwise_xnor_similarity_array64, PackedArray64};
use crate::hdc::vector::{BinaryHDVector, HDVector};
use crate::hdc::fhrr::FHRRVector;
use crate::hdc::vsa_trait::VsaVector;
use crate::vsa::Codebook;
use rayon::prelude::*;

/// Result of a cleanup memory lookup.
#[derive(Debug, Clone)]
pub struct CleanupResult {
    /// Index of the best-matching prototype.
    pub index: usize,
    /// Similarity score of the best match in [0, 1] or [-1, 1].
    pub similarity: f64,
    /// The prototype vector itself.
    pub prototype: HDVector,
}

/// Auto-associative cleanup memory backed by a codebook of prototypes.
///
/// ## Example
/// ```ignore
/// let memory = CleanupMemory::new(codebook);
/// let result = memory.cleanup(&noisy_vector);
/// println!("Best match: index {} with sim {:.4}", result.index, result.similarity);
/// ```
pub struct CleanupMemory {
    codebook: Codebook,
    use_packed: bool,
}

impl CleanupMemory {
    /// Build a cleanup memory from a pre-existing codebook.
    ///
    /// Packed similarity is used automatically when the codebook has
    /// pre-computed bit-packed signatures.
    pub fn new(codebook: Codebook) -> Self {
        let use_packed =
            !codebook.packed.is_empty() && codebook.packed[0].len() == codebook.dim.div_ceil(64);
        CleanupMemory {
            codebook,
            use_packed,
        }
    }

    /// Non-panicking variant of [`CleanupMemory::cleanup`].
    ///
    /// Returns `None` if the codebook is empty.
    pub fn try_cleanup(&self, query: &HDVector) -> Option<CleanupResult> {
        let (best_idx, best_sim) = self.codebook.try_best_match(query, self.use_packed)?;
        Some(CleanupResult {
            index: best_idx,
            similarity: best_sim,
            prototype: self.codebook.weights[best_idx].clone(),
        })
    }

    /// Find the closest prototype to `query`.
    ///
    /// Uses packed XNOR-popcount similarity when the codebook supports it,
    /// otherwise falls back to cosine similarity.
    ///
    /// # Panics
    /// Panics if the codebook is empty. Check [`CleanupMemory::is_empty`] first,
    /// or use [`CleanupMemory::try_cleanup`].
    pub fn cleanup(&self, query: &HDVector) -> CleanupResult {
        assert!(
            !self.codebook.weights.is_empty(),
            "CleanupMemory::cleanup called on empty codebook (vocab_size = 0)"
        );
        self.try_cleanup(query)
            .expect("codebook is non-empty")
    }

    /// Clean up multiple queries in a single call.
    ///
    /// Uses rayon parallelism for batches of 16 or more queries.
    pub fn batch_cleanup(&self, queries: &[HDVector]) -> Vec<CleanupResult> {
        if queries.len() >= 16 {
            queries.par_iter().map(|q| self.cleanup(q)).collect()
        } else {
            queries.iter().map(|q| self.cleanup(q)).collect()
        }
    }

    /// Batch cleanup using packed-only similarity for D=4096.
    ///
    /// Uses `batch_similarity_array64` for maximum SIMD throughput.
    /// Panics if the codebook dimension is not 4096 or if packed data
    /// is unavailable.
    pub fn batch_cleanup_packed4096(&self, queries: &[&PackedArray64]) -> Vec<CleanupResult> {
        assert_eq!(self.codebook.dim, 4096, "packed4096 requires D=4096");
        assert!(
            !self.codebook.packed.is_empty(),
            "codebook has no packed data"
        );

        let mut results = Vec::with_capacity(queries.len());
        for query_packed in queries {
            let mut best_idx = 0;
            let mut best_sim = f64::NEG_INFINITY;

            for (i, p) in self.codebook.packed.iter().enumerate() {
                let sig: &PackedArray64 = p
                    .as_slice()
                    .try_into()
                    .expect("packed signature must be 64 words");
                let sim = wordwise_xnor_similarity_array64(query_packed, sig);
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = i;
                }
            }

            results.push(CleanupResult {
                index: best_idx,
                similarity: best_sim,
                prototype: self.codebook.weights[best_idx].clone(),
            });
        }

        results
    }

    /// Number of prototypes in the memory.
    pub fn len(&self) -> usize {
        self.codebook.vocab_size
    }

    pub fn is_empty(&self) -> bool {
        self.codebook.vocab_size == 0
    }

    /// Access the underlying codebook.
    pub fn codebook(&self) -> &Codebook {
        &self.codebook
    }
}

/// Binary cleanup memory for `BinaryHDVector` prototypes.
///
/// Uses XOR-popcount similarity exclusively. Efficient for large
/// binary codebooks where bitwise operations dominate.
pub struct BinaryCleanupMemory {
    prototypes: Vec<BinaryHDVector>,
}

impl BinaryCleanupMemory {
    pub fn new(prototypes: Vec<BinaryHDVector>) -> Self {
        BinaryCleanupMemory { prototypes }
    }

    /// Non-panicking variant of [`BinaryCleanupMemory::cleanup`].
    pub fn try_cleanup(&self, query: &BinaryHDVector) -> Option<(usize, f64, BinaryHDVector)> {
        if self.prototypes.is_empty() {
            return None;
        }
        let mut best_idx = 0;
        let mut best_sim = f64::NEG_INFINITY;

        for (i, p) in self.prototypes.iter().enumerate() {
            let sim = query.bipolar_similarity(p);
            if sim > best_sim {
                best_sim = sim;
                best_idx = i;
            }
        }

        Some((best_idx, best_sim, self.prototypes[best_idx].clone()))
    }

    /// Find the closest binary prototype to `query`.
    ///
    /// Returns `(index, bipolar_similarity, prototype)` where similarity is in
    /// `[-1, 1]` (matching `CleanupMemory`'s convention).
    ///
    /// # Panics
    /// Panics if `prototypes` is empty. Check [`BinaryCleanupMemory::is_empty`] first,
    /// or use [`BinaryCleanupMemory::try_cleanup`].
    pub fn cleanup(&self, query: &BinaryHDVector) -> (usize, f64, BinaryHDVector) {
        assert!(
            !self.prototypes.is_empty(),
            "BinaryCleanupMemory::cleanup called on empty prototype list"
        );
        self.try_cleanup(query).expect("prototypes is non-empty")
    }

    /// Clean up multiple binary queries in a single call (parallelized via `rayon` for batches ≥ 16).
    pub fn batch_cleanup(&self, queries: &[BinaryHDVector]) -> Vec<(usize, f64, BinaryHDVector)> {
        if queries.len() >= 16 {
            queries.par_iter().map(|q| self.cleanup(q)).collect()
        } else {
            queries.iter().map(|q| self.cleanup(q)).collect()
        }
    }

    pub fn len(&self) -> usize {
        self.prototypes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }
}

/// Phase cleanup memory for `FHRRVector` prototypes.
///
/// Uses cosine similarity over phase angles to find the nearest
/// prototype in FHRR space. Unlike `CleanupMemory`, this operates
/// on phase vectors rather than real-valued bipolar vectors.
pub struct FhrrCleanupMemory {
    prototypes: Vec<FHRRVector>,
}

impl FhrrCleanupMemory {
    pub fn new(prototypes: Vec<FHRRVector>) -> Self {
        FhrrCleanupMemory { prototypes }
    }

    /// Non-panicking variant of [`FhrrCleanupMemory::cleanup`].
    pub fn try_cleanup(&self, query: &FHRRVector) -> Option<(usize, f64, FHRRVector)> {
        if self.prototypes.is_empty() {
            return None;
        }
        let mut best_idx = 0;
        let mut best_sim = f64::NEG_INFINITY;

        for (i, p) in self.prototypes.iter().enumerate() {
            let sim = FHRRVector::cosine_similarity(query, p);
            if sim > best_sim {
                best_sim = sim;
                best_idx = i;
            }
        }

        Some((best_idx, best_sim, self.prototypes[best_idx].clone()))
    }

    /// Find the closest phase prototype to `query`.
    ///
    /// # Panics
    /// Panics if `prototypes` is empty. Check [`FhrrCleanupMemory::is_empty`] first,
    /// or use [`FhrrCleanupMemory::try_cleanup`].
    pub fn cleanup(&self, query: &FHRRVector) -> (usize, f64, FHRRVector) {
        assert!(
            !self.prototypes.is_empty(),
            "FhrrCleanupMemory::cleanup called on empty prototype list"
        );
        self.try_cleanup(query).expect("prototypes is non-empty")
    }

    /// Clean up multiple FHRR queries in a single call (parallelized via `rayon` for batches ≥ 16).
    pub fn batch_cleanup(&self, queries: &[FHRRVector]) -> Vec<(usize, f64, FHRRVector)> {
        if queries.len() >= 16 {
            queries.par_iter().map(|q| self.cleanup(q)).collect()
        } else {
            queries.iter().map(|q| self.cleanup(q)).collect()
        }
    }

    pub fn len(&self) -> usize {
        self.prototypes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prototypes.is_empty()
    }
}

/// Generic labeled associative cleanup memory over any [`VsaVector`] architecture.
///
/// Associates arbitrary labels `L` (e.g. `String`, `usize`, enums) with prototype
/// hypervectors of type `V` (`HDVector`, `BinaryHDVector`, `FHRRVector`, `GHRRVector`)
/// and performs non-panicking nearest-neighbor recall and top-k retrieval.
#[derive(Clone, Debug)]
pub struct LabeledCleanupMemory<V, L = String> {
    entries: Vec<(L, V)>,
}

impl<V, L> Default for LabeledCleanupMemory<V, L> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V, L> LabeledCleanupMemory<V, L> {
    /// Create an empty labeled cleanup memory.
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    /// Number of stored prototypes.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no prototypes are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Remove all registered prototypes.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl<V: VsaVector, L> LabeledCleanupMemory<V, L> {
    /// Register a labeled prototype hypervector.
    pub fn insert(&mut self, label: L, vector: V) {
        self.entries.push((label, vector));
    }

    /// Find the closest prototype to `query`, returning `(&label, similarity)`,
    /// or `None` if the memory is empty.
    pub fn cleanup(&self, query: &V) -> Option<(&L, f64)> {
        let mut best: Option<(&L, f64)> = None;
        for (label, proto) in &self.entries {
            let sim = query.cosine_similarity(proto);
            if best.is_none_or(|(_, s)| sim > s) {
                best = Some((label, sim));
            }
        }
        best
    }

    /// Return up to `k` closest prototypes to `query` sorted by descending similarity.
    pub fn top_k(&self, query: &V, k: usize) -> Vec<(&L, f64)> {
        if k == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let mut scored: Vec<(&L, f64)> = self
            .entries
            .iter()
            .map(|(label, proto)| (label, query.cosine_similarity(proto)))
            .collect();
        let cmp_desc = |a: &(&L, f64), b: &(&L, f64)| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
        };
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, cmp_desc);
            scored.truncate(k);
        }
        scored.sort_by(cmp_desc);
        scored
    }
}

impl<V: VsaVector + Sync, L: Sync> LabeledCleanupMemory<V, L> {
    /// Parallel nearest-neighbor recall via `rayon` when `entries.len() >= 256`.
    pub fn par_cleanup(&self, query: &V) -> Option<(&L, f64)> {
        if self.entries.len() < 256 {
            return self.cleanup(query);
        }
        self.entries
            .par_iter()
            .map(|(label, proto)| (label, query.cosine_similarity(proto)))
            .reduce_with(|a, b| if a.1 >= b.1 { a } else { b })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdc::vector::HDVector;
    use crate::vsa::Codebook;

    #[test]
    fn test_cleanup_identity() {
        let dim = 256;
        let vocab_size = 10;
        let codebook = Codebook::random(vocab_size, dim);
        let memory = CleanupMemory::new(codebook.clone());

        for i in 0..vocab_size {
            let query = codebook.weights[i].binarize();
            let result = memory.cleanup(&query);
            assert_eq!(result.index, i, "cleanup must find identical vector");
            assert!(
                result.similarity > 0.99,
                "identical vector similarity must be near 1.0"
            );
        }
    }

    #[test]
    fn test_cleanup_noisy() {
        let dim = 256;
        let vocab_size = 10;
        let codebook = Codebook::random(vocab_size, dim);
        let memory = CleanupMemory::new(codebook.clone());

        // Add noise to a prototype and verify cleanup recovers it
        let idx = 4;
        let original = &codebook.weights[idx];
        let noisy_data: Vec<f64> = original
            .data()
            .iter()
            .map(|&x| {
                if rand::random::<f64>() < 0.2 {
                    -x // flip 20% of bits
                } else {
                    x
                }
            })
            .collect();
        let noisy = HDVector::from_slice(&noisy_data);

        let result = memory.cleanup(&noisy);
        assert_eq!(
            result.index, idx,
            "cleanup must recover nearest prototype from noisy input"
        );
    }

    #[test]
    fn test_binary_cleanup_memory() {
        use crate::hdc::vector::BinaryHDVector;
        let dim = 256;
        let n = 8;
        let prototypes: Vec<BinaryHDVector> = (0..n).map(|_| BinaryHDVector::random(dim)).collect();
        let memory = BinaryCleanupMemory::new(prototypes.clone());

        for (i, p) in prototypes.iter().enumerate().take(n) {
            let (idx, sim, _) = memory.cleanup(p);
            assert_eq!(idx, i);
            assert!((sim - 1.0).abs() < 0.001);
        }
    }

    #[test]
    fn test_cleanup_memory_empty() {
        let codebook = Codebook::new(0, 64);
        let memory = CleanupMemory::new(codebook);
        assert!(memory.is_empty());
        assert_eq!(memory.len(), 0);
    }

    #[test]
    #[should_panic(expected = "empty codebook")]
    fn test_cleanup_memory_empty_panics() {
        let codebook = Codebook::new(0, 64);
        let memory = CleanupMemory::new(codebook);
        let q = HDVector::random(64);
        memory.cleanup(&q);
    }

    #[test]
    #[should_panic(expected = "empty prototype list")]
    fn test_binary_cleanup_memory_empty_panics() {
        let memory = BinaryCleanupMemory::new(vec![]);
        let q = BinaryHDVector::random(64);
        memory.cleanup(&q);
    }

    #[test]
    #[should_panic(expected = "empty prototype list")]
    fn test_fhrr_cleanup_memory_empty_panics() {
        let memory = FhrrCleanupMemory::new(vec![]);
        let q = FHRRVector::random(64);
        memory.cleanup(&q);
    }

    #[test]
    fn test_try_cleanup_non_panicking() {
        let map_empty = CleanupMemory::new(Codebook::new(0, 64));
        assert!(map_empty.try_cleanup(&HDVector::random(64)).is_none());

        let bsc_empty = BinaryCleanupMemory::new(vec![]);
        assert!(bsc_empty.try_cleanup(&BinaryHDVector::random(64)).is_none());

        let fhrr_empty = FhrrCleanupMemory::new(vec![]);
        assert!(fhrr_empty.try_cleanup(&FHRRVector::random(64)).is_none());
    }

    #[test]
    fn test_labeled_cleanup_memory_all_architectures() {
        use crate::hdc::ghrr::GHRRVector;

        let mut map_mem: LabeledCleanupMemory<HDVector, &str> = LabeledCleanupMemory::new();
        assert!(map_mem.cleanup(&HDVector::random(128)).is_none());
        let a = HDVector::random(128);
        let b = HDVector::random(128);
        map_mem.insert("alpha", a.clone());
        map_mem.insert("beta", b.clone());
        let (lbl, sim) = map_mem.cleanup(&a).unwrap();
        assert_eq!(*lbl, "alpha");
        assert!(sim > 0.99);
        assert_eq!(map_mem.top_k(&a, 2).len(), 2);

        let mut bsc_mem: LabeledCleanupMemory<BinaryHDVector, usize> = LabeledCleanupMemory::new();
        let ba = BinaryHDVector::random(128);
        bsc_mem.insert(10, ba.clone());
        bsc_mem.insert(20, BinaryHDVector::random(128));
        assert_eq!(*bsc_mem.cleanup(&ba).unwrap().0, 10);

        let mut fhrr_mem: LabeledCleanupMemory<FHRRVector, &str> = LabeledCleanupMemory::new();
        let fa = FHRRVector::random(128);
        fhrr_mem.insert("phase_a", fa.clone());
        assert_eq!(*fhrr_mem.cleanup(&fa).unwrap().0, "phase_a");

        let mut ghrr_mem: LabeledCleanupMemory<GHRRVector, &str> = LabeledCleanupMemory::new();
        let ga = GHRRVector::random(64);
        ghrr_mem.insert("unitary_a", ga.clone());
        assert_eq!(*ghrr_mem.cleanup(&ga).unwrap().0, "unitary_a");
    }
}
