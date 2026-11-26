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
use crate::error::{GuddaError, GuddaResult};
use crate::hdc::vsa_trait::VsaVector;

use crate::bsc::{BinaryHDVector as BscVector, BscSetup};
use crate::fhrr::{FHRRVector as FhrrVector, FhrrSetup};
use crate::map::{HDVector as MapVector, MapSetup};

/// Unified representation selector for GuddaLM VSA systems.
///
/// This enum lets generic setup code choose one of the three
/// canonical VSA modes without hard-coding type-specific branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VsaMode {
    Map,
    Bsc,
    Fhrr,
}

impl VsaMode {
    pub fn default_dim(self) -> usize {
        match self {
            VsaMode::Map => MapSetup::DEFAULT_DIM,
            VsaMode::Bsc => BscSetup::DEFAULT_DIM,
            VsaMode::Fhrr => FhrrSetup::DEFAULT_DIM,
        }
    }
}

/// Common system-level options for any VSA representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VsaSystemOptions {
    pub mode: VsaMode,
    pub dim: usize,
}

impl Default for VsaSystemOptions {
    fn default() -> Self {
        Self {
            mode: VsaMode::Map,
            dim: MapSetup::DEFAULT_DIM,
        }
    }
}

impl VsaSystemOptions {
    pub fn new(mode: VsaMode, dim: usize) -> Self {
        Self { mode, dim }
    }

    pub fn map(dim: usize) -> Self {
        Self::new(VsaMode::Map, dim)
    }

    pub fn bsc(dim: usize) -> Self {
        Self::new(VsaMode::Bsc, dim)
    }

    pub fn fhrr(dim: usize) -> Self {
        Self::new(VsaMode::Fhrr, dim)
    }
}

/// High-level VSA configuration builder.
///
/// Use this when you want a single system configurator that clearly
/// distinguishes MAP, BSC, and FHRR setups under the same API.
pub struct VsaSystem {
    pub mode: VsaMode,
    pub dim: usize,
}

impl VsaSystem {
    pub fn new(options: VsaSystemOptions) -> Self {
        Self {
            mode: options.mode,
            dim: options.dim,
        }
    }

    pub fn mode(&self) -> VsaMode {
        self.mode
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn random(&self) -> GuddaResult<SystemVector> {
        self.new_vector(|mode, dim| match mode {
            VsaMode::Map => MapSetup::random(dim).into(),
            VsaMode::Bsc => BscSetup::from_hd(&MapSetup::random(dim)).into(),
            VsaMode::Fhrr => FhrrSetup::random(dim).into(),
        })
    }

    pub fn zeros(&self) -> GuddaResult<SystemVector> {
        self.new_vector(|mode, dim| match mode {
            VsaMode::Map => MapSetup::zeros(dim).into(),
            VsaMode::Bsc => BscSetup::from_hd(&MapSetup::zeros(dim)).into(),
            VsaMode::Fhrr => FhrrSetup::zeros(dim).into(),
        })
    }

    #[inline(always)]
    fn new_vector<F>(&self, f: F) -> GuddaResult<SystemVector>
    where
        F: FnOnce(VsaMode, usize) -> SystemVector,
    {
        Ok(f(self.mode, self.dim))
    }
}

/// Opaque vector handle for system-level code that needs to stay
/// representation-agnostic.
///
/// Internally this is just a tagged wrapper around one of the three
/// concrete VSA vector types. Downcast back to concrete types if you
/// need representation-specific APIs.
#[derive(Debug, Clone)]
pub enum SystemVector {
    Map(MapVector),
    Bsc(BscVector),
    Fhrr(FhrrVector),
}

impl SystemVector {
    /// Return the dimensionality of this vector.
    pub fn dim(&self) -> usize {
        match self {
            SystemVector::Map(v) => v.dim(),
            SystemVector::Bsc(v) => v.dim(),
            SystemVector::Fhrr(v) => v.dim(),
        }
    }

    /// Return the VSA representation mode (`Map`, `Bsc`, or `Fhrr`).
    pub fn mode(&self) -> VsaMode {
        match self {
            SystemVector::Map(_) => VsaMode::Map,
            SystemVector::Bsc(_) => VsaMode::Bsc,
            SystemVector::Fhrr(_) => VsaMode::Fhrr,
        }
    }

    /// Verify that `other` shares the same representation mode and dimensionality.
    fn check_compat(&self, other: &Self) -> GuddaResult<()> {
        if self.mode() != other.mode() {
            return Err(GuddaError::Config(format!(
                "VSA mode mismatch: {:?} vs {:?}",
                self.mode(),
                other.mode()
            )));
        }
        if self.dim() != other.dim() {
            return Err(GuddaError::DimMismatch {
                expected: self.dim(),
                got: other.dim(),
            });
        }
        Ok(())
    }

    /// Bind two `SystemVector`s using the active representation's binding operator.
    ///
    /// Returns an error if the two vectors differ in [`VsaMode`] or dimensionality.
    pub fn bind(&self, other: &Self) -> GuddaResult<Self> {
        self.check_compat(other)?;
        Ok(match (self, other) {
            (SystemVector::Map(a), SystemVector::Map(b)) => SystemVector::Map(a.bind(b)),
            (SystemVector::Bsc(a), SystemVector::Bsc(b)) => SystemVector::Bsc(a.bind(b)),
            (SystemVector::Fhrr(a), SystemVector::Fhrr(b)) => SystemVector::Fhrr(a.bind(b)),
            _ => unreachable!("mode compatibility already checked"),
        })
    }

    /// Unbind `other` from `self` using the active representation's inverse binding operator.
    ///
    /// Returns an error if the two vectors differ in [`VsaMode`] or dimensionality.
    pub fn unbind(&self, other: &Self) -> GuddaResult<Self> {
        self.check_compat(other)?;
        Ok(match (self, other) {
            (SystemVector::Map(a), SystemVector::Map(b)) => SystemVector::Map(a.unbind(b)),
            (SystemVector::Bsc(a), SystemVector::Bsc(b)) => SystemVector::Bsc(a.unbind(b)),
            (SystemVector::Fhrr(a), SystemVector::Fhrr(b)) => SystemVector::Fhrr(a.unbind(b)),
            _ => unreachable!("mode compatibility already checked"),
        })
    }

    /// Bundle (superpose) two `SystemVector`s using the active representation's bundling operator.
    ///
    /// Returns an error if the two vectors differ in [`VsaMode`] or dimensionality.
    pub fn bundle(&self, other: &Self) -> GuddaResult<Self> {
        self.check_compat(other)?;
        Ok(match (self, other) {
            (SystemVector::Map(a), SystemVector::Map(b)) => SystemVector::Map(a.bundle(b)),
            (SystemVector::Bsc(a), SystemVector::Bsc(b)) => SystemVector::Bsc(a.bundle(b)),
            (SystemVector::Fhrr(a), SystemVector::Fhrr(b)) => SystemVector::Fhrr(a.bundle(b)),
            _ => unreachable!("mode compatibility already checked"),
        })
    }

    /// Permute (cyclically shift/rotate) this vector by `shift` positions.
    pub fn permute(&self, shift: usize) -> Self {
        match self {
            SystemVector::Map(v) => SystemVector::Map(v.permute(shift)),
            SystemVector::Bsc(v) => SystemVector::Bsc(v.permute(shift)),
            SystemVector::Fhrr(v) => SystemVector::Fhrr(v.permute(shift)),
        }
    }

    /// Compute cosine similarity between two `SystemVector`s.
    ///
    /// Returns an error if the two vectors differ in [`VsaMode`] or dimensionality.
    pub fn cosine_similarity(&self, other: &Self) -> GuddaResult<f64> {
        self.check_compat(other)?;
        Ok(match (self, other) {
            (SystemVector::Map(a), SystemVector::Map(b)) => VsaVector::cosine_similarity(a, b),
            (SystemVector::Bsc(a), SystemVector::Bsc(b)) => VsaVector::cosine_similarity(a, b),
            (SystemVector::Fhrr(a), SystemVector::Fhrr(b)) => VsaVector::cosine_similarity(a, b),
            _ => unreachable!("mode compatibility already checked"),
        })
    }
}

impl From<MapVector> for SystemVector {
    fn from(value: MapVector) -> Self {
        SystemVector::Map(value)
    }
}

impl From<BscVector> for SystemVector {
    fn from(value: BscVector) -> Self {
        SystemVector::Bsc(value)
    }
}

impl From<FhrrVector> for SystemVector {
    fn from(value: FhrrVector) -> Self {
        SystemVector::Fhrr(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_setup_creates_vectors() {
        for mode in [VsaMode::Map, VsaMode::Bsc, VsaMode::Fhrr] {
            let options = VsaSystemOptions::new(mode, 1024);
            let system = VsaSystem::new(options);
            let v = system.random().unwrap();
            assert_eq!(v.dim(), 1024);
        }
    }

    #[test]
    fn test_vsa_mode_and_options_derives() {
        use std::collections::HashSet;

        assert_eq!(VsaMode::Map, VsaMode::Map);
        assert_ne!(VsaMode::Map, VsaMode::Bsc);

        let mut set = HashSet::new();
        set.insert(VsaMode::Map);
        set.insert(VsaMode::Bsc);
        assert!(set.contains(&VsaMode::Map));

        let opt1 = VsaSystemOptions::map(1024);
        let opt2 = VsaSystemOptions::new(VsaMode::Map, 1024);
        let opt3 = VsaSystemOptions::bsc(1024);
        assert_eq!(opt1, opt2);
        assert_ne!(opt1, opt3);
    }

    #[test]
    fn test_system_vector_operations_and_mismatch() {
        for mode in [VsaMode::Map, VsaMode::Bsc, VsaMode::Fhrr] {
            let sys = VsaSystem::new(VsaSystemOptions::new(mode, 512));
            let a = sys.random().unwrap();
            let b = sys.random().unwrap();
            let bound = a.bind(&b).unwrap();
            let recovered = bound.unbind(&b).unwrap();
            let sim = a.cosine_similarity(&recovered).unwrap();
            assert!(sim > 0.65, "mode {:?} bind/unbind sim = {}", mode, sim);

            let bundled = a.bundle(&b).unwrap();
            assert_eq!(bundled.dim(), 512);
            let permuted = a.permute(3);
            assert_eq!(permuted.mode(), mode);
        }

        let map_v = VsaSystem::new(VsaSystemOptions::map(256)).random().unwrap();
        let bsc_v = VsaSystem::new(VsaSystemOptions::bsc(256)).random().unwrap();
        assert!(map_v.bind(&bsc_v).is_err());

        let map_512 = VsaSystem::new(VsaSystemOptions::map(512)).random().unwrap();
        assert!(matches!(
            map_v.cosine_similarity(&map_512),
            Err(GuddaError::DimMismatch { expected: 256, got: 512 })
        ));
    }
}
