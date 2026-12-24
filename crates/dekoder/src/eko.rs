//! Utilities for reading and writing an eko output.
use serde::{Deserialize, Deserializer};
use std::ffi::OsStr;
use std::fs::{File, remove_dir_all};
use std::io::{BufWriter, Read};
use std::path::PathBuf;

use crate::{EKOError, Operator, Result};

/// Default rel. error for the float comparison inside `EvolutionPoint`.
const EP_CMP_RTOL: f64 = 1e-5;
/// Default abs. error for the float comparison inside `EvolutionPoint`.
const EP_CMP_ATOL: f64 = 1e-3;
/// Metadata file name.
const METADATA_FILE: &str = "metadata.yaml";
/// Theory card file name.
const THEORY_FILE: &str = "theory.yaml";
/// Operator card file name.
const OPERATOR_FILE: &str = "operator.yaml";

/// A reference point in the evolution atlas.
#[derive(Deserialize)]
pub struct EvolutionPoint {
    /// Evolution scale.
    pub scale: f64,
    /// Number of flavors
    pub nf: i64,
}

/// Metadata values stored in an EKO metadata card.
pub struct Metadata {
    /// Metadata schema version.
    pub data_version: i64,
    /// Evolution origin point as `(scale, number of flavors)`.
    pub origin: EvolutionPoint,
    /// EKO data version.
    pub version: String,
    /// The x-grid used by the EKO output.
    pub xgrid: Vec<f64>,
}

/// Raw metadata representation used to normalize legacy EKO schemas.
#[derive(Deserialize)]
struct RawMetadata {
    data_version: i64,
    #[serde(deserialize_with = "deserialize_evolution_point")]
    origin: EvolutionPoint,
    version: String,
    xgrid: Option<Vec<f64>>,
    bases: Option<RawBases>,
}

#[derive(Deserialize)]
struct RawBases {
    xgrid: Vec<f64>,
}

// Port of the `metadata.py` `from_raw` function.
impl Metadata {
    fn from_raw(mut raw: RawMetadata) -> Result<Self> {
        if raw.data_version == 1 {
            let mut version = raw.version.split('.');
            let major = version.next();
            let minor = version.next();

            if major == Some("0") && minor == Some("13") {
                update_metadata_v1(&mut raw);
            } else if major == Some("0") && minor == Some("14") {
                update_metadata_v2(&mut raw);
            }
        }

        let xgrid = raw.xgrid.ok_or_else(|| {
            EKOError::IOError(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "metadata is missing xgrid",
            ))
        })?;

        Ok(Self {
            data_version: raw.data_version,
            origin: raw.origin,
            version: raw.version,
            xgrid,
        })
    }
}

fn update_metadata_v1(raw: &mut RawMetadata) {
    raw.data_version = 1;
    raw.xgrid = raw.bases.take().map(|bases| bases.xgrid);
}

fn update_metadata_v2(raw: &mut RawMetadata) {
    raw.data_version = 2;
    raw.xgrid = raw.bases.take().map(|bases| bases.xgrid);
}

fn deserialize_evolution_point<'de, D>(
    deserializer: D,
) -> std::result::Result<EvolutionPoint, D::Error>
where
    D: Deserializer<'de>,
{
    let (scale, nf) = <(f64, i64)>::deserialize(deserializer)?;
    Ok(EvolutionPoint { scale, nf })
}

/// Reimplementation of [`np.isclose`](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html#numpy-isclose).
fn is_close(a: f64, b: f64, rtol: f64, atol: f64) -> bool {
    (a - b).abs() <= atol + rtol * b.abs()
}

impl PartialEq for EvolutionPoint {
    /// Comparator using default tolerance for float comparisons.
    fn eq(&self, other: &Self) -> bool {
        self.nf == other.nf && is_close(self.scale, other.scale, EP_CMP_RTOL, EP_CMP_ATOL)
    }
}

impl Eq for EvolutionPoint {}

/// EKO output
pub struct EKO {
    /// Working directory
    path: PathBuf,
    /// final operators
    operators: crate::inventory::Inventory<EvolutionPoint>,
}

/// Operators directory.
const DIR_OPERATORS: &str = "operators/";
/// Buffer capacity for tar writer
const TAR_WRITER_CAPACITY: usize = 128 * 1024;

impl EKO {
    /// Check our working directory is safe.
    fn assert_working_dir(&self) -> Result<()> {
        self.path
            .exists()
            .then_some(())
            .ok_or(EKOError::NoWorkingDir)
    }

    /// Remove the working directory.
    pub fn destroy(&self) -> Result<()> {
        self.assert_working_dir()?;
        Ok(remove_dir_all(&self.path)?)
    }

    /// Write the content to an archive `dst` and remove the working directory.
    pub fn write_and_destroy(&self, dst: PathBuf) -> Result<()> {
        self.write(dst)?;
        self.destroy()
    }

    /// Write the content to an archive `dst`.
    pub fn write(&self, dst: PathBuf) -> Result<()> {
        self.assert_working_dir()?;
        // create writer
        let dst_file = File::create(dst)?;
        let dst_file = BufWriter::with_capacity(TAR_WRITER_CAPACITY, dst_file);
        let mut ar = tar::Builder::new(dst_file);
        ar.follow_symlinks(false);
        // do it!
        Ok(ar.append_dir_all(".", &self.path)?)
    }

    /// Extract tar file from `src` to `dst`.
    pub fn extract(src: PathBuf, dst: PathBuf) -> Result<Self> {
        let mut ar = tar::Archive::new(File::open(&src)?);
        for entry in ar.entries()? {
            let entry = entry?;
            let entry_type = entry.header().entry_type();
            if entry_type.is_symlink() || entry_type.is_hard_link() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!(
                        "Links are not allowed in tar archive: {}",
                        entry.path()?.display()
                    ),
                )
                .into());
            }
        }
        let mut ar = tar::Archive::new(File::open(src)?);
        ar.unpack(&dst)?;
        Self::load_opened(dst)
    }

    /// Load an EKO from a directory `path` (instead of tar).
    pub fn load_opened(path: PathBuf) -> Result<Self> {
        let mut operators = crate::inventory::Inventory::new(path.join(DIR_OPERATORS));
        operators.load_keys()?;
        let obj = Self { path, operators };
        obj.assert_working_dir()?;
        Ok(obj)
    }

    /// List available evolution points.
    pub fn available_operators(&self) -> Vec<&EvolutionPoint> {
        self.operators.keys()
    }

    /// Check if the operator at the evolution point `ep` is available.
    pub fn has_operator(&self, ep: &EvolutionPoint) -> bool {
        self.operators.has(ep)
    }

    /// Load the operator at the evolution point `ep` from disk.
    pub fn load_operator(&self, ep: &EvolutionPoint) -> Result<Operator> {
        self.assert_working_dir()?;
        self.operators.load(ep)
    }

    /// Read metadata and cards from `src`.
    /// The function avoids extracting the (large) operators.
    /// Returns `(metadata, theory, operator)`, with metadata deserialized.
    pub fn read_eko_cards(src: PathBuf) -> Result<(Metadata, String, String)> {
        let mut ar = tar::Archive::new(File::open(src)?);

        let mut metadata: Option<Metadata> = None;
        let mut theory: Option<String> = None;
        let mut operator: Option<String> = None;

        for entry in ar.entries()? {
            let mut entry = entry?;
            // get the file name (last component of the path)
            let card = {
                let path = entry.path()?;
                let name = match path.file_name() {
                    Some(n) => n,
                    None => continue,
                };

                if name == OsStr::new(METADATA_FILE) {
                    0
                } else if name == OsStr::new(THEORY_FILE) {
                    1
                } else if name == OsStr::new(OPERATOR_FILE) {
                    2
                } else {
                    continue;
                }
            };

            let mut contents = String::new();
            entry.read_to_string(&mut contents)?;

            if card == 0 {
                let raw: RawMetadata = yaml_serde::from_str(&contents)?;
                metadata = Some(Metadata::from_raw(raw)?);
            } else if card == 1 {
                theory = Some(contents);
            } else {
                operator = Some(contents);
            }
        }

        Ok((
            metadata.ok_or(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{METADATA_FILE} not found"),
            ))?,
            theory.ok_or(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{THEORY_FILE} not found"),
            ))?,
            operator.ok_or(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{OPERATOR_FILE} not found"),
            ))?,
        ))
    }
}
