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

#[cfg(unix)]
#[test]
fn extract_rejects_symlink() {
    use std::fs::File;

    let parent = assert_fs::TempDir::new().unwrap();
    let secret_dir = parent.child("secret");
    secret_dir.create_dir_all().unwrap();
    let sentinel = secret_dir.child("sentinel.txt");
    sentinel.write_str("secret-sentinel-data").unwrap();

    let tar_path = parent.child("symlink_eko.tar");
    {
        let mut ar = tar::Builder::new(File::create(tar_path.path()).unwrap());

        let metadata = b"data_version: 3\norigin:\n  - 2.0\n  - 4\nversion: \"0.15.1\"\nxgrid:\n  - 0.1\n  - 1.0\n";
        let mut meta_header = tar::Header::new_gnu();
        meta_header.set_size(metadata.len() as u64);
        meta_header.set_mode(0o644);
        meta_header.set_cksum();
        ar.append_data(&mut meta_header, "metadata.yaml", &metadata[..])
            .unwrap();

        let mut dir_header = tar::Header::new_gnu();
        dir_header.set_entry_type(tar::EntryType::Directory);
        dir_header.set_size(0);
        dir_header.set_mode(0o755);
        dir_header.set_cksum();
        ar.append_data(&mut dir_header, "operators", std::io::empty())
            .unwrap();

        let mut link_header = tar::Header::new_gnu();
        link_header.set_entry_type(tar::EntryType::Symlink);
        link_header.set_size(0);
        link_header.set_mode(0o777);
        link_header.set_cksum();
        ar.append_link(&mut link_header, "external_link", "../secret")
            .unwrap();

        ar.finish().unwrap();
    }

    let dst = parent.child("extract_dst");
    dst.create_dir_all().unwrap();
    let res = EKO::extract(tar_path.path().to_path_buf(), dst.path().to_path_buf());
    assert!(
        res.is_err(),
        "EKO::extract should reject archives containing symlinks"
    );
}

#[cfg(unix)]
#[test]
fn write_does_not_embed_external_symlink_target() {
    use std::ffi::OsStr;
    use std::fs::File;
    use std::io::Read;
    use std::os::unix::fs::symlink;

    let sentinel_contents = "secret-sentinel-data";
    let external_dir = assert_fs::TempDir::new().unwrap();
    let sentinel = external_dir.child("sentinel.txt");
    sentinel.write_str(sentinel_contents).unwrap();

    let src = test_data_path("v3.tar");
    let dst = assert_fs::TempDir::new().unwrap();
    let eko = EKO::extract(src, dst.path().to_path_buf()).unwrap();

    let link_path = dst.child("external_link");
    symlink(external_dir.path(), link_path.path()).unwrap();

    let out_tar = assert_fs::NamedTempFile::new("write_symlink_test.tar").unwrap();
    eko.write(out_tar.path().to_path_buf()).unwrap();

    let mut found_symlink = false;
    let mut ar = tar::Archive::new(File::open(out_tar.path()).unwrap());
    for entry in ar.entries().unwrap() {
        let mut entry = entry.unwrap();
        let entry_path = entry.path().unwrap().into_owned();
        if entry_path.file_name() == Some(OsStr::new("external_link")) {
            assert!(
                entry.header().entry_type().is_symlink(),
                "external_link should be stored as a symlink entry, got {:?}",
                entry.header().entry_type()
            );
            found_symlink = true;
        }
        assert!(
            !entry_path.ends_with("sentinel.txt"),
            "EKO::write should not embed external sentinel file via symlink at {:?}",
            entry_path
        );
        if entry.header().entry_type().is_file() {
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf).unwrap();
            assert!(
                !buf.windows(sentinel_contents.len())
                    .any(|w| w == sentinel_contents.as_bytes()),
                "EKO::write embedded sentinel contents in {:?}",
                entry_path
            );
        }
    }
    assert!(
        found_symlink,
        "output archive should preserve the external_link entry as a symlink"
    );
}
