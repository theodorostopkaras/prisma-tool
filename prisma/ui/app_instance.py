"""The Dash app instance (assets are served from ``prisma/ui/assets``)."""
import dash


app = dash.Dash(
    __name__,
    title='PRISMA - PDR Results Interactive Simulation Mapping & Analysis',
    meta_tags=[{'name': 'viewport', 'content': 'width=device-width, initial-scale=1'}],
    suppress_callback_exceptions=True,
)
server = app.server
