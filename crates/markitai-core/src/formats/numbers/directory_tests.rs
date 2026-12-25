use super::super::super::{extract, extract_directory};
use super::*;
use std::io::{Cursor, Read};

const FIXTURE: &[u8] = include_bytes!("fixtures/test-1.numbers");

fn expand(root: &Path, bytes: &[u8]) {
    fs::create_dir_all(root).unwrap();
    let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    // Creation order deliberately differs from the package's ZIP order.
    for index in (0..zip.len()).rev() {
        let mut part = zip.by_index(index).unwrap();
        let path = root.join(part.enclosed_name().unwrap());
        if part.is_dir() {
            fs::create_dir_all(path).unwrap();
        } else {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let mut bytes = Vec::new();
            part.read_to_end(&mut bytes).unwrap();
            fs::write(path, bytes).unwrap();
        }
    }
}

fn fixture() -> (tempfile::TempDir, PathBuf) {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("表格 ❄.NuMbErS");
    expand(&path, FIXTURE);
    (temp, path)
}

#[test]
fn both_independent_mit_packages_have_identical_zip_and_directory_results() {
    for bytes in [
        FIXTURE,
        include_bytes!("fixtures/test-formats.numbers").as_slice(),
    ] {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("表格 ❄.NuMbErS");
        expand(&path, bytes);
        fs::write(path.join(".DS_Store"), b"ignored Finder metadata").unwrap();
        fs::write(path.join("Index/.DS_Store"), b"nested Finder metadata").unwrap();
        let zip = extract(bytes).unwrap();
        let directory = extract_directory(&path).unwrap();
        assert_eq!(directory.markdown, zip.markdown);
        assert_eq!(directory.metadata, zip.metadata);
        assert_eq!(directory.warnings, zip.warnings);
        assert!(directory.assets.is_empty());
        assert!(zip.assets.is_empty());
        assert!(directory.metadata["table_count"].as_u64().unwrap() > 0);
        let (archive, _) = open(&path).unwrap();
        assert!(matches!(
            archive.package().form,
            iwork::package::Form::Directory
        ));
    }
}

#[test]
fn directory_depth_boundary_retains_tables_and_rejects_deeper_entries() {
    let (_temp, root) = fixture();
    let mut folder = root.clone();
    for _ in 0..MAX_DEPTH - 1 {
        folder.push("nested");
    }
    fs::create_dir_all(&folder).unwrap();
    fs::write(folder.join("metadata"), b"unused").unwrap();
    assert!(
        extract_directory(&root)
            .unwrap()
            .markdown
            .contains("YYY\\_4\\_2")
    );
    fs::create_dir(folder.join("deeper")).unwrap();
    fs::write(folder.join("deeper/metadata"), b"unused").unwrap();
    assert!(
        extract_directory(&root)
            .unwrap_err()
            .to_string()
            .contains("8-level")
    );
}

#[test]
fn all_files_and_directories_count_toward_the_node_boundary() {
    let (_temp, root) = fixture();
    let initial = inventory(&root).unwrap().entries.len();
    fs::create_dir(root.join("unused")).unwrap();
    for index in initial + 1..MAX_ENTRIES {
        fs::write(root.join(format!("unused/{index}")), []).unwrap();
    }
    assert_eq!(inventory(&root).unwrap().entries.len(), MAX_ENTRIES);
    assert!(
        extract_directory(&root)
            .unwrap()
            .markdown
            .contains("YYY\\_4\\_2")
    );
    fs::write(root.join(".DS_Store"), []).unwrap();
    assert!(
        extract_directory(&root)
            .unwrap_err()
            .to_string()
            .contains("4096-node")
    );
}

#[test]
fn declared_file_and_aggregate_limits_reject_before_large_reads() {
    let temp = tempfile::tempdir().unwrap();
    let oversized = temp.path().join("oversized.numbers");
    fs::create_dir(&oversized).unwrap();
    File::create(oversized.join("part"))
        .unwrap()
        .set_len(MAX_PART as u64 + 1)
        .unwrap();
    assert!(
        extract_directory(&oversized)
            .unwrap_err()
            .to_string()
            .contains("32 MiB")
    );
    let aggregate = temp.path().join("aggregate.numbers");
    fs::create_dir(&aggregate).unwrap();
    for index in 0..5 {
        File::create(aggregate.join(format!("part{index}")))
            .unwrap()
            .set_len(MAX_PART as u64)
            .unwrap();
    }
    assert!(
        extract_directory(&aggregate)
            .unwrap_err()
            .to_string()
            .contains("128 MiB")
    );
    // Finder data is ignored semantically, not a way around the size budget.
    fs::rename(oversized.join("part"), oversized.join(".DS_Store")).unwrap();
    assert!(
        extract_directory(&oversized)
            .unwrap_err()
            .to_string()
            .contains("32 MiB")
    );
}

#[test]
fn unsupported_containers_are_explicit_and_broken_iwa_is_not_empty_success() {
    for marker in ["index.xml", "index.xml.gz", ".iwpv2"] {
        let temp = tempfile::tempdir().unwrap();
        fs::write(temp.path().join(marker), b"unsupported container").unwrap();
        assert!(matches!(
            extract_directory(temp.path()),
            Err(crate::Error::Unsupported(_))
        ));
    }
    let bad_index_zip = tempfile::tempdir().unwrap();
    fs::write(bad_index_zip.path().join("Index.zip"), b"not a zip").unwrap();
    assert!(
        extract_directory(bad_index_zip.path())
            .unwrap_err()
            .to_string()
            .contains("invalid ZIP")
    );
    let (_temp, root) = fixture();
    let name = inventory(&root)
        .unwrap()
        .entries
        .into_iter()
        .find(|entry| entry.name.ends_with(".iwa"))
        .unwrap()
        .name;
    fs::write(root.join(name), [0, 255, 255, 255]).unwrap();
    assert!(
        extract_directory(&root)
            .unwrap_err()
            .to_string()
            .contains("truncated IWA")
    );
    let temp = tempfile::tempdir().unwrap();
    assert!(extract_directory(temp.path()).is_err());
}

#[test]
fn index_zip_directory_and_single_file_packages_decode_and_enforce_caps() {
    use std::io::Write;
    let mut doc = iwork::Document::new_spreadsheet("SheetA", "TableA", 2, 2).unwrap();
    doc.set_cell("TableA", 0, 0, iwork::table::CellValue::Text("Key".into()))
        .unwrap();
    doc.set_cell("TableA", 1, 0, iwork::table::CellValue::Text("Val".into()))
        .unwrap();
    let saved_dir = tempfile::tempdir().unwrap();
    let saved_path = saved_dir.path().join("base.numbers");
    doc.save(&saved_path).unwrap();
    let raw_zip = fs::read(&saved_path).unwrap();

    // Repack Index/*.iwa into Index.zip while keeping Metadata/* outside.
    let mut outer_archive = zip::ZipArchive::new(Cursor::new(&raw_zip)).unwrap();
    let mut index_zip_buf = zip::ZipWriter::new(Cursor::new(Vec::new()));
    let mut metadata_entries: Vec<(String, Vec<u8>)> = Vec::new();
    for i in 0..outer_archive.len() {
        let mut entry = outer_archive.by_index(i).unwrap();
        let name = entry.name().unwrap().into_owned();
        if entry.is_dir() {
            continue;
        }
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        if name.starts_with("Index/") {
            index_zip_buf
                .start_file(&name, zip::write::SimpleFileOptions::default())
                .unwrap();
            index_zip_buf.write_all(&bytes).unwrap();
        } else {
            metadata_entries.push((name, bytes));
        }
    }
    let index_zip_bytes = index_zip_buf.finish().unwrap().into_inner();

    // 1. Directory package with Index.zip + Metadata/Properties.plist succeeds.
    let dir_pkg = tempfile::tempdir().unwrap();
    let pkg_root = dir_pkg.path().join("packed.numbers");
    fs::create_dir_all(&pkg_root).unwrap();
    fs::write(pkg_root.join("Index.zip"), &index_zip_bytes).unwrap();
    for (name, bytes) in &metadata_entries {
        let dst = pkg_root.join(name);
        fs::create_dir_all(dst.parent().unwrap()).unwrap();
        fs::write(dst, bytes).unwrap();
    }
    let extracted_dir = extract_directory(&pkg_root).unwrap();
    assert!(extracted_dir.markdown.contains("Key"));
    assert!(extracted_dir.markdown.contains("Val"));

    // 2. Directory package with Index.zip ONLY (missing Metadata/Properties.plist) fails.
    let missing_props = tempfile::tempdir().unwrap();
    fs::write(missing_props.path().join("Index.zip"), &index_zip_bytes).unwrap();
    assert!(
        extract_directory(missing_props.path())
            .unwrap_err()
            .to_string()
            .contains("Metadata/Properties.plist")
    );

    // 3. Single-file ZIP with nested Index.zip succeeds and matches directory output.
    let mut single_zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
    single_zip
        .start_file("Index.zip", zip::write::SimpleFileOptions::default())
        .unwrap();
    single_zip.write_all(&index_zip_bytes).unwrap();
    for (name, bytes) in &metadata_entries {
        single_zip
            .start_file(name, zip::write::SimpleFileOptions::default())
            .unwrap();
        single_zip.write_all(bytes).unwrap();
    }
    let single_bytes = single_zip.finish().unwrap().into_inner();
    let extracted_zip = extract(&single_bytes).unwrap();
    assert_eq!(extracted_zip.markdown, extracted_dir.markdown);

    // 4. Path traversal inside Index.zip is rejected.
    let mut bad_inner = zip::ZipWriter::new(Cursor::new(Vec::new()));
    bad_inner
        .start_file(
            "../Index/Document.iwa",
            zip::write::SimpleFileOptions::default(),
        )
        .unwrap();
    bad_inner.write_all(b"evil").unwrap();
    let bad_inner_bytes = bad_inner.finish().unwrap().into_inner();
    let traversal_dir = tempfile::tempdir().unwrap();
    fs::write(traversal_dir.path().join("Index.zip"), &bad_inner_bytes).unwrap();
    assert!(
        extract_directory(traversal_dir.path())
            .unwrap_err()
            .to_string()
            .contains("unsafe ZIP entry name")
    );

    // 5. Zip bomb inside Index.zip is rejected before decompression.
    let mut bomb_inner = zip::ZipWriter::new(Cursor::new(Vec::new()));
    bomb_inner
        .start_file(
            "Index/bomb.bin",
            zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated),
        )
        .unwrap();
    let zeros = [0u8; 65536];
    for _ in 0..=MAX_PART / zeros.len() {
        bomb_inner.write_all(&zeros).unwrap();
    }
    let bomb_bytes = bomb_inner.finish().unwrap().into_inner();
    let bomb_dir = tempfile::tempdir().unwrap();
    fs::write(bomb_dir.path().join("Index.zip"), &bomb_bytes).unwrap();
    assert!(
        extract_directory(bomb_dir.path())
            .unwrap_err()
            .to_string()
            .contains("exceeds its size limit")
    );
}

#[test]
fn changed_file_length_is_rejected_against_the_inventory() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("part");
    fs::write(&path, b"original").unwrap();
    let saved = inventory(temp.path()).unwrap();
    fs::write(&path, b"short").unwrap();
    assert!(
        read_entry(&saved.root, &saved.entries[0])
            .unwrap_err()
            .to_string()
            .contains("changed")
    );
}

#[cfg(unix)]
#[test]
fn internal_file_directory_and_finder_symlinks_are_rejected() {
    use std::os::unix::fs::symlink;
    for name in ["file", "directory", ".DS_Store"] {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("package.numbers");
        expand(&root, FIXTURE);
        let target = temp.path().join("outside");
        if name == "directory" {
            fs::create_dir(&target).unwrap();
        } else {
            fs::write(&target, b"outside bytes").unwrap();
        }
        symlink(&target, root.join(name)).unwrap();
        assert!(
            extract_directory(&root)
                .unwrap_err()
                .to_string()
                .contains("symbolic link")
        );
    }
}

#[cfg(unix)]
#[test]
fn non_utf8_names_are_rejected_by_the_filesystem_or_the_reader() {
    use std::os::unix::ffi::OsStringExt;
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join(std::ffi::OsString::from_vec(vec![0xff]));
    match fs::write(path, []) {
        Ok(()) => assert!(
            extract_directory(temp.path())
                .unwrap_err()
                .to_string()
                .contains("not UTF-8")
        ),
        Err(error) => {
            assert_eq!(error.raw_os_error(), Some(libc::EILSEQ));
            eprintln!(
                "Filesystem rejected the non-UTF-8 fixture with EILSEQ; reader rejection is not exercised on this filesystem."
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn backslash_and_socket_entries_fail_without_opening_them() {
    use std::os::unix::net::UnixListener;
    let temp = tempfile::tempdir().unwrap();
    fs::write(temp.path().join("unsafe\\name"), []).unwrap();
    assert!(
        extract_directory(temp.path())
            .unwrap_err()
            .to_string()
            .contains("invalid package entry name")
    );
    let temp = tempfile::tempdir().unwrap();
    let _socket = UnixListener::bind(temp.path().join("socket")).unwrap();
    assert!(
        extract_directory(temp.path())
            .unwrap_err()
            .to_string()
            .contains("non-regular")
    );
}

#[cfg(unix)]
#[test]
fn fifo_is_rejected_before_open_and_same_size_replacement_is_detected() {
    use std::os::unix::ffi::OsStrExt;
    let temp = tempfile::tempdir().unwrap();
    let fifo = temp.path().join("fifo");
    let c_path = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    // The NUL-terminated path is private to this test and remains alive during
    // the syscall. No reader or writer is needed to reject the resulting FIFO.
    assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    assert!(
        extract_directory(temp.path())
            .unwrap_err()
            .to_string()
            .contains("non-regular")
    );
    fs::remove_file(fifo).unwrap();
    fs::write(temp.path().join("part"), b"original").unwrap();
    let saved = inventory(temp.path()).unwrap();
    fs::rename(temp.path().join("part"), temp.path().join("old")).unwrap();
    fs::write(temp.path().join("part"), b"replaced").unwrap();
    assert!(
        read_entry(&saved.root, &saved.entries[0])
            .unwrap_err()
            .to_string()
            .contains("changed")
    );
}

#[test]
fn the_inventory_lists_entries_by_name_whatever_the_directory_order() {
    let (_temp, root) = fixture();
    let names: Vec<String> = inventory(&root)
        .unwrap()
        .entries
        .into_iter()
        .map(|entry| entry.name)
        .collect();
    assert!(names.len() > 3 && names.iter().any(|name| name.contains('/')));
    assert!(names.windows(2).all(|pair| pair[0] < pair[1]), "{names:?}");
}
