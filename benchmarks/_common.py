"""Helpers shared by the benchmarks of the pixel functions and of the spherical harmonic transforms."""

import platform
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

RESULTS_PATH = Path(__file__).parent / 'results'
CHART_STYLES = ('default', 'dark_background')


def cpu_name() -> str:
    """Return the model name of the CPU."""
    if platform.system() == 'Linux':
        try:
            with open('/proc/cpuinfo') as file:
                for line in file:
                    if line.startswith('model name'):
                        return line.split(':', 1)[1].strip()
        except OSError:
            pass
    elif platform.system() == 'Darwin':
        try:
            command = ['/usr/sbin/sysctl', '-n', 'machdep.cpu.brand_string']
            return subprocess.check_output(command, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return platform.processor() or platform.machine()


def git_commit() -> str | None:
    """Return the commit checked out in the repository of the benchmarks, or None without git."""
    try:
        command = ['git', 'rev-parse', 'HEAD']
        output = subprocess.check_output(command, cwd=Path(__file__).parent, text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    return output.strip()


def slugify(text: str) -> str:
    """Return the text in lower case, its runs of characters other than letters and digits replaced by a hyphen."""
    return re.sub(r'[^a-z0-9]+', '-', text.lower()).strip('-')


def export_charts(draw: Callable[[], Figure], path_template: str | Path) -> list[Path]:
    """Draw a chart in each style of ``CHART_STYLES`` and save it as a PNG with a transparent background.

    The ``{style}`` field of ``path_template`` is replaced by the name of the style, without its
    underscores: ``default`` or ``darkbackground``.
    """
    paths = []
    for style in CHART_STYLES:
        path = Path(str(path_template).format(style=style.replace('_', '')))
        path.parent.mkdir(parents=True, exist_ok=True)
        with plt.style.context(style):
            figure = draw()
            figure.savefig(path, transparent=True)
            plt.close(figure)
        paths.append(path)
    return paths
