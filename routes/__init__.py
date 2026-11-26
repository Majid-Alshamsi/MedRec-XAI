"""Blueprint registration."""
from flask import Flask

from . import api, main, prediction, ai


def register_blueprints(app: Flask) -> None:
    app.register_blueprint(main.bp)
    app.register_blueprint(prediction.bp)
    app.register_blueprint(api.bp)
    app.register_blueprint(ai.bp)
