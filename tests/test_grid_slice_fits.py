"""grid_fit slice FITS: KoSens card layout, exact values, user overrides."""
import warnings

import numpy as np
from astropy.io import fits

from prisma.core import grid_fit as gf


def _rows(cfg=None):
    cfg = cfg or {}
    return [dict(key=k, value='', default=('auto' if s == 'auto' else cfg.get(k, '')),
                 comment=c, auto=s == 'auto') for k, s, c in gf.KOSENS_HEADER_CARDS]


def test_config_defaults_shared_only_and_converted():
    flat = {'element_abundances.c': 2.34e-4, 'element_abundances.o': 4.47e-4,
            'dust.composition': 1, 'heating.pe_method': 0,
            'physical_params.line_width': 2.0e5, 'physical_params.metallicity': 1.0}
    out = gf.config_header_defaults(flat, varying_paths=['element_abundances.o'])
    assert out['ABUNDC'] == 2.34e-4 and 'ABUNDO' not in out    # varying -> empty
    assert out['DUST'].startswith('WD01') and out['HEAT'] == 'Bakes & Tielens 1994'
    assert out['DVDOP'] == 2.0                                   # cm/s -> km/s


def test_write_slice_fits_kosens_layout(tmp_path):
    x = np.logspace(1, 3, 4)               # evenly spaced in log10 -> WCS
    y = np.array([1.0, 2.0, 5.0])          # uneven -> table only
    Z = np.array([[1e-45, np.nan, 2.0, 3.0],
                  [4.0, 5.0, 6.0, 7.0],
                  [8.0, 9.0, 1e30, 0.0]])
    auto = {'TITLE': 'N(CO)', 'BUNIT': 'cm-2', 'DATAMIN': 0.0, 'DATAMAX': 1e30}
    auto.update(gf.slice_axis_cards(x, y, x_name='Density n_H', y_name='FUV field χ',
                                    x_unit='cm⁻³', x_log=True, y_log=False))
    rows = _rows({'ABUNDC': 2.34e-4})
    next(r for r in rows if r['key'] == 'AUTHOR')['value'] = 'Me'      # user override
    next(r for r in rows if r['key'] == 'TITLE')['value'] = 'my title'  # beats auto
    rows.append(dict(key='TELESCOP', value='none', default='', comment='', auto=False))
    path = tmp_path / 's.fits'
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        gf.write_slice_fits(str(path), Z, x, y, gf.resolve_header_cards(rows, auto),
                            overlay=2 * Z)
    with fits.open(path, checksum=True) as h:
        np.testing.assert_array_equal(h[0].data, Z)        # float64: 1e-45 kept, NaN kept
        hdr = h[0].header
        kos = [k for k, _s, _c in gf.KOSENS_HEADER_CARDS]
        assert [k for k in hdr if k in kos] == kos          # every KoSens card, same order
        assert hdr['AUTHOR'] == 'Me' and hdr['TITLE'] == 'my title'
        assert hdr['ABUNDC'] == 2.34e-4 and hdr['BUNIT'] == 'cm-2'
        assert hdr['TAUUV'] is None                         # not loadable -> empty card
        assert hdr['CTYPE1'] == 'log(Density n_H)' and hdr['CUNIT1'] == 'cm-3'
        assert hdr['CTYPE2'] == 'FUV field chi'
        assert np.isclose(hdr['CRVAL1'], 1.0) and np.isclose(hdr['CDELT1'], 2 / 3)
        assert hdr['CDELT2'] is None                        # uneven axis: no WCS step
        assert hdr['TELESCOP'] == 'none' and 'CHECKSUM' in hdr
        np.testing.assert_array_equal(h['XAXIS'].data['VALUE'], x)
        np.testing.assert_array_equal(h['YAXIS'].data['VALUE'], y)
        np.testing.assert_array_equal(h['OVERLAY'].data, 2 * Z)
