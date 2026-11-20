"""Native Load-tab path chooser helpers (no GUI)."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prisma.ui import app_instance
from prisma.ui import file_dialogs


def test_load_source_from_pick_file_uses_parent():
    with tempfile.TemporaryDirectory() as tmp:
        grid = os.path.join(tmp, 'grid')
        os.makedirs(grid)
        model = os.path.join(grid, 'Model100_50_20_00_10_15.hdf5')
        with open(model, 'w', encoding='utf-8') as fh:
            fh.write('x')
        assert file_dialogs._load_source_from_pick(model) == os.path.abspath(grid)


def test_load_source_from_pick_folder_kept():
    with tempfile.TemporaryDirectory() as tmp:
        grid = os.path.join(tmp, 'grid')
        os.makedirs(grid)
        assert file_dialogs._load_source_from_pick(grid) == os.path.abspath(grid)


def test_dialog_start_dir_from_file_and_missing():
    with tempfile.TemporaryDirectory() as tmp:
        grid = os.path.join(tmp, 'grid')
        os.makedirs(grid)
        model = os.path.join(grid, 'model.hdf5')
        with open(model, 'w', encoding='utf-8') as fh:
            fh.write('x')
        assert file_dialogs._dialog_start_dir(model) == os.path.abspath(grid)
        missing = os.path.join(grid, 'no', 'such', 'dir')
        assert file_dialogs._dialog_start_dir(missing) == os.path.abspath(grid)
        assert os.path.isdir(file_dialogs._dialog_start_dir(''))


def test_resolve_browse_path_keep_file():
    with tempfile.TemporaryDirectory() as tmp:
        cube = os.path.join(tmp, 'cube.fits')
        with open(cube, 'w', encoding='utf-8') as fh:
            fh.write('x')
        assert file_dialogs._resolve_browse_path(cube, keep='file') == os.path.abspath(cube)
        assert file_dialogs._resolve_browse_path(cube, keep='folder') == os.path.abspath(tmp)
        assert file_dialogs._resolve_browse_path(cube, keep='as_picked') == os.path.abspath(cube)


def test_browse_buttons_on_layout():
    ids = {spec['button'] for spec in file_dialogs._PATH_BROWSE}
    inputs = {spec['input'] for spec in file_dialogs._PATH_BROWSE}
    assert 'btn-browse-dir' in ids
    assert 'btn-browse-obs-fits' in ids
    assert 'btn-browse-cv-path' in ids
    assert 'btn-browse-fit-output' in ids
    assert 'obs-fits-path' in inputs
    assert 'cv-path' in inputs
    assert 'fit-output-dir' in inputs
    layout = app_instance.app.layout
    markup = str(layout)
    for btn_id in ids:
        assert btn_id in markup


def test_run_dialog_crash_is_not_cancel(monkeypatch):
    """Issue #1: a crashing chooser falls through; exit 1 is Cancel."""
    monkeypatch.setenv('LD_LIBRARY_PATH', '/opt/conda/lib')
    py = sys.executable
    # child sees a clean LD_LIBRARY_PATH
    assert file_dialogs._run_dialog([py, '-c', 'import os;print(os.environ.get("LD_LIBRARY_PATH","clean"))']) == 'clean'
    assert file_dialogs._run_dialog([py, '-c', 'import sys;sys.exit(1)']) == ''
    assert file_dialogs._run_dialog([py, '-c', 'import os;os.abort()']) is None
    assert file_dialogs._run_dialog([py, '-c', 'import sys;sys.exit(127)']) is None
    # crash in first backend -> next backend is used
    assert file_dialogs._first_dialog(lambda: None, lambda: '/picked') == '/picked'


if __name__ == '__main__':
    test_load_source_from_pick_file_uses_parent()
    test_load_source_from_pick_folder_kept()
    test_dialog_start_dir_from_file_and_missing()
    test_resolve_browse_path_keep_file()
    test_browse_buttons_on_layout()
    print('ok')


def test_load_grid_browse_picks_folders():
    """Load-tab grid Browse opens a folder chooser, so a 1000-file folder is never listed."""
    load_buttons = {'btn-browse-dir', 'btn-browse-chem', 'btn-browse-simline',
                    'btn-browse-overlay', 'btn-browse-chem-overlay',
                    'btn-browse-simline-overlay'}
    modes = {s['button']: s['mode'] for s in file_dialogs._PATH_BROWSE if s['button'] in load_buttons}
    assert modes == dict.fromkeys(load_buttons, 'directory')


def test_grid_fits_export_browse_is_folder():
    spec = next(s for s in file_dialogs._PATH_BROWSE if s['button'] == 'btn-browse-grid-fits')
    assert spec['input'] == 'grid-fits-dir' and spec['mode'] == 'directory'
