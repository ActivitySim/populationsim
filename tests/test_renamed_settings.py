# PopulationSim
# See full license in LICENSE.txt.

import logging
import warnings

import pytest

from populationsim.core import config


def test_old_timeout_name_warns_and_is_ignored(caplog):
    settings = {"INTEGIZER_TIMEOUT": 30}
    with caplog.at_level(logging.WARNING, logger="populationsim.core.config"):
        with pytest.warns(UserWarning, match="INTEGIZER_TIMEOUT"):
            config.warn_renamed_settings(settings)
    assert "Rename INTEGIZER_TIMEOUT to INTEGERIZER_TIMEOUT" in caplog.text
    assert "INTEGERIZER_TIMEOUT is not set, so its default is used" in caplog.text
    assert settings == {"INTEGIZER_TIMEOUT": 30}


def test_old_name_alongside_new_name_names_the_value_in_use():
    settings = {"INTEGIZER_TIMEOUT": 30, "INTEGERIZER_TIMEOUT": 120}
    with pytest.warns(
        UserWarning, match="INTEGERIZER_TIMEOUT is set to 120 and is used instead"
    ):
        config.warn_renamed_settings(settings)


def test_current_name_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config.warn_renamed_settings({"INTEGERIZER_TIMEOUT": 120})
