use assert_fs::prelude::*;
use predicates::prelude::*;
use std::path::PathBuf;

use dekoder::eko::{EKO, EvolutionPoint};

// assert_fs will clean up the directories for us,
// so for the most part we don't need worry about that.

fn test_data_path(name: &str) -> PathBuf {
    let base: PathBuf = [env!("CARGO_MANIFEST_DIR"), "..", "..", "tests", "data"]
        .iter()
        .collect();
    let src = base.join(name);
    assert!(predicate::path::exists().eval(&src));
    src
}

// Mirrors the eko_test_paths fixture in tests/conftest.py.
fn eko_test_paths() -> Vec<(PathBuf, i64, &'static str)> {
    [
        ("v1-0.13.tar", 1, "0.13.5"),
        ("v1-0.14.tar", 2, "0.14.0"),
        ("v3.tar", 3, "0.15.1"),
    ]
    .iter()
    .map(|(name, data_version, version)| (test_data_path(name), *data_version, *version))
    .collect()
}

#[test]
fn open() {
    let src = test_data_path("v3.tar");
    let dst = assert_fs::TempDir::new().unwrap();
    // open
    let _eko = EKO::extract(src.to_owned(), dst.to_owned()).unwrap();
    let metadata = dst.child("metadata.yaml");
    metadata.assert(predicate::path::exists());
}

#[test]
fn destroy() {
    let src = test_data_path("v3.tar");
    let dst = assert_fs::TempDir::new().unwrap();
    {
        // extract + destroy
        let eko = EKO::extract(src.to_owned(), dst.to_owned()).unwrap();
        eko.destroy().unwrap();
    }
    dst.assert(predicate::path::missing());
}

#[test]
fn save_as_other() {
    let src = test_data_path("v3.tar");
    let dst = assert_fs::TempDir::new().unwrap();
    // open
    let eko = EKO::extract(src.to_owned(), dst.to_owned()).unwrap();
    // write to somewhere else
    let tarb = assert_fs::NamedTempFile::new("write_test.tar").unwrap();
    eko.write(tarb.to_owned()).unwrap();
    tarb.assert(predicate::path::exists());
}

#[test]
fn has_operator() {
    let src = test_data_path("v3.tar");
    let dst = assert_fs::TempDir::new().unwrap();
    // open
    let eko = EKO::extract(src.to_owned(), dst.to_owned()).unwrap();
    // check there is only one:
    assert!(eko.available_operators().len() == 1);
    // ask for one
    let ep = EvolutionPoint {
        scale: 10000.,
        nf: 4,
    };
    // it is the one
    assert!(ep.eq(eko.available_operators()[0]));
    assert!(eko.has_operator(&ep));
}

#[test]
fn load_operator() {
    let src = test_data_path("v3.tar");
    let dst = assert_fs::TempDir::new().unwrap();
    // open
    let eko = EKO::extract(src.to_owned(), dst.to_owned()).unwrap();
    // load
    let ep = EvolutionPoint {
        scale: 10000.,
        nf: 4,
    };
    let operator = eko.load_operator(&ep).unwrap();
    assert!(operator.op.is_some());
    assert!(operator.err.is_some());
    let op = operator.op.unwrap();
    assert!(op.dim().0 > 0);
    assert!(op.dim().0 == operator.err.unwrap().dim().0);
}

#[test]
fn read_eko_cards() {
    for (path, data_version, version) in eko_test_paths() {
        let (metadata, theory, operator) = EKO::read_eko_cards(path).unwrap();
        assert_eq!(metadata.data_version, data_version);
        assert!(metadata.origin == EvolutionPoint { scale: 2.0, nf: 4 });
        assert_eq!(metadata.version, version);
        assert!(!metadata.xgrid.is_empty());
        assert!(!theory.is_empty());
        assert!(!operator.is_empty());
    }
}
