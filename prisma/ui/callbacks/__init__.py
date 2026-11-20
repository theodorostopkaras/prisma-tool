"""Dash callbacks, one module per tab; importing this package registers them."""
from prisma.ui.callbacks import common  # noqa: F401
from prisma.ui.callbacks import load  # noqa: F401
from prisma.ui.callbacks import model_setup  # noqa: F401
from prisma.ui.callbacks import profiles  # noqa: F401
from prisma.ui.callbacks import thermal  # noqa: F401
from prisma.ui.callbacks import chemistry  # noqa: F401
from prisma.ui.callbacks import grids  # noqa: F401
from prisma.ui.callbacks import intensities  # noqa: F401
from prisma.ui.callbacks import interp_error  # noqa: F401
from prisma.ui.callbacks import probe_ranking  # noqa: F401
from prisma.ui.callbacks import cr_attenuation  # noqa: F401
from prisma.ui.callbacks import atten_impact  # noqa: F401
from prisma.ui.callbacks import spectra  # noqa: F401
from prisma.ui.callbacks import map_fit  # noqa: F401
from prisma.ui.callbacks import bug_report  # noqa: F401
