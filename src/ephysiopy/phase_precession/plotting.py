import warnings

import matplotlib
import matplotlib.colors as colours
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.signal import argrelextrema

from ephysiopy.common.fieldcalcs import (
    FieldProps,
    RunProps,
)
from ephysiopy.common.statscalcs import (
    CircStatsResults,
)
from ephysiopy.common.utils import BinnedData, flatten_list, repeat_ind, clean_kwargs
from ephysiopy.io.recording import AxonaTrial
from ephysiopy.visualise.plotting import _add_colour_wheel
from ephysiopy.visualise.utils import (
    colored_line,
    zoom_effect,
)


def plot_phase_precession(
    phase, normalised_position, slope, intercept, ax=None, **kwargs
):
    """
    Plot the phase precession of spikes in a field.

    Parameters
    ----------
    phase : np.ndarray
        The phase of the LFP signal at each spike time.
    normalised_position : np.ndarray
        The normalised position of the animal at each spike time.
    slope : float
        The slope of the phase precession.
    intercept : float
        The intercept of the phase precession.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure and axes will be created.
    **kwargs : dict
        Additional keyword arguments for plotting.

    """

    if ax is None:
        _, ax = plt.subplots()

    # scatter plot of phase vs normalised position
    # repeat the y-axis values for clarity
    mm = (0, -4 * np.pi, -2 * np.pi, 2 * np.pi, 4 * np.pi)
    kwargs = clean_kwargs(plt.scatter, kwargs)
    for m in mm:
        ax.plot((-1, 1), (-slope + intercept + m, slope + intercept + m), "r", lw=3)
        ax.scatter(normalised_position, phase + m, s=6, c="k", **kwargs)

    ax.set_xlim(-1, 1)
    xtick_locs = np.linspace(-1, 1, 3)
    ax.set_xticks(xtick_locs, list(map(str, xtick_locs)))
    ax.set_yticks(sorted(mm), ["-4π", "-2π", "0", "2π", "4π"])
    ax.set_ylim(-2 * np.pi, 4 * np.pi)
    subaxis_title_fontsize = 8
    ax.set_ylabel("Phase", fontsize=subaxis_title_fontsize)
    ax.set_xlabel("Normalised position", fontsize=subaxis_title_fontsize)

    return ax


def imshow_phase_precession(
    normalised_position, normalised_phase, fig_params=None, **kwargs
):
    """
    Plots a heat map type representation of phase precession and the scatter plot of the phase vs normalised position.

    Parameters
    ----------
    normalised_phase : np.ndarray
        The normalised phase of the LFP signal at each spike time.
    normalised_position : np.ndarray
        The normalised position of the animal at each spike time.
    fig_params : dict, optional
        Dictionary of parameters for the figure, such as size and title.
    **kwargs : dict
        Additional keyword arguments for plotting.

    """

    n_pos_bins = kwargs.get("pos_bins", 21)
    n_phase_bins = kwargs.get("phase_bins", 36)
    smooth = kwargs.get("smooth", True)
    regressor = kwargs.get("regressor", "Normalised position")
    result = kwargs.pop("result", None)

    # we will repeat the phase values for clarity so we need to make
    # sure the bins are set up to accomodate this and double
    # the size of the phase data adding 2*pi to the phase values to repeat them
    _normalised_phase = np.concatenate([normalised_phase, normalised_phase + 2 * np.pi])
    _normalised_position = np.concatenate([normalised_position, normalised_position])

    X, Y = np.meshgrid(
        np.linspace(-1, 1, n_pos_bins), np.linspace(0, 4 * np.pi, n_phase_bins * 2)
    )
    hh = np.histogram2d(
        np.array(_normalised_phase),
        np.array(_normalised_position),
        bins=(n_phase_bins * 2, n_pos_bins),
        range=((0, 4 * np.pi), (-1, 1)),
    )

    h = hh[0]

    if smooth:
        # smooth over the phase dimension to make it look nicer
        from scipy.ndimage import gaussian_filter

        h = gaussian_filter(hh[0], sigma=(1, 5))

    def __do_plot__(axs):
        plot_regressor(
            regressor,
            normalised_position,
            normalised_phase,
            result,
            ax=axs[0],
            **kwargs,
        )
        ax = axs[1]
        pmesh = ax.pcolormesh(X, Y, h, shading="nearest")
        ax.set_xlim(-1, 1)
        xtick_locs = np.linspace(-1, 1, 3)
        ax.set_ylim(0, 4 * np.pi)
        ax.set_xticks(xtick_locs, list(map(str, xtick_locs)))
        ax.set_yticks(
            [0, np.pi, 2 * np.pi, 3 * np.pi, 4 * np.pi], ["0", "π", "2π", "3π", "4π"]
        )
        ax.set_xlabel("Normalised position")
        plt.colorbar(pmesh, ax=ax, label="Spike count")

    if fig_params is not None:
        with plt.rc_context(fig_params):
            _, ax = plt.subplots(nrows=1, ncols=2)
            __do_plot__(ax)
    else:
        _, ax = plt.subplots(nrows=1, ncols=2)
        __do_plot__(ax)
    return ax


# TODO: This is a mess
def plot_runs_and_precession(trial: AxonaTrial, fp: list[FieldProps]):
    """
    Plot runs versus time where the colour of the line indicates
    directional heading. The field limits are also plotted and spikes are
    overlaid on the runs. Boxes delineate the runs that have been identified
    in field_props. Also plots phase precession for each field.
    Yeah it doesn't do almost any of the above..
    """
    # warn if the trial has not been masked/ filtered
    if trial.filter is None:
        warnings.warn(
            "Trial has not been filtered. "
            "Consider applying a position filter before plotting runs."
        )

    plt.figure(constrained_layout=True)

    time = np.arange(0, trial.PosCalcs.duration, 1 / trial.PosCalcs.sample_rate)
    run_labels = np.zeros_like(time)
    for i, f in enumerate(fp):
        for r in f.runs:
            run_labels[r.slice] = i

    [plt.plot(r.xy[0], time[r.slice], color="lightgrey", zorder=0) for r in fp[0].runs]

    plt.show()


# TODO: This is unfinished and needs to be completed...
def plot_field_and_runs(trial: AxonaTrial, field_props: list[FieldProps]):
    """
    Parameters
    ----------
    trial : AxonaTrial
        The trial containing the position and spike data.
    field_props : list[FieldProps]
        List of FieldProps objects containing run and LFP data.

    Notes
    -----
    Plot runs versus time where the colour of the line indicates
    directional heading. The field limits are also plotted and spikes are
    overlaid on the runs. Boxes delineate the runs that have been identified
    in field_props
    """

    fig, ax = plt.subplots(layout="constrained")
    time = np.arange(0, trial.PosCalcs.duration, 1 / trial.PosCalcs.sample_rate)

    ax.set_ylim(0, time[-1])
    ax.set_xlim(0, np.nanmax(trial.PosCalcs.xy[0].data))
    ax.set_xticklabels([])

    # plot all the position data as a light grey line in the background
    ax.plot(
        trial.PosCalcs.xy[0],
        time,
        color="lightgrey",
        zorder=0,
    )

    xy = field_props[0].runs[0].xy
    tail = (0.55, 0.025) if xy[0, -1] - xy[0, 0] < 0 else (0.45, 0.025)
    head = (0.45, 0.025) if xy[0, -1] - xy[0, 0] < 0 else (0.55, 0.025)

    arrow = mpatches.FancyArrowPatch(tail, head, mutation_scale=100, color="black")
    ax.add_patch(arrow)

    _add_colour_wheel(ax, fig, bbox=(0.05, 0.6, 0.1, 0.1))

    be = field_props[0].binned_data.bin_edges[0]

    for f in field_props:
        # add the field limits as a shaded area
        slice = f.slice[0]
        ax.axvspan(be[slice.start], be[slice.stop], alpha=0.3)
        for irun in f.runs:
            # annotate the run with its run number
            run_time = np.arange(irun.slice.start, irun.slice.stop) / irun.sample_rate
            # draw the run as a black line
            ax.plot(irun.xy[0], run_time, color="black", zorder=1)

            # colour spike positions by phase of firing
            x = irun.spiking_var("xy")
            t = irun.spiking_var("time")
            spike_phase = np.ravel(irun.lfp.spiking_var("phase"))
            norm = colours.Normalize(-np.pi, np.pi, False)
            ax.scatter(
                x,
                t,
                c=spike_phase,
                cmap="hsv",
                norm=norm,
                s=10,
                zorder=2,
            )
            xmax = np.nanmax(irun.xy[0])
            ymax = time[irun.run_stop - 1]
            ax.annotate(str(irun.label), xy=(xmax, ymax))
    # fig.colorbar(lc, orientation="horizontal", label="Direction (degrees)")

    divider = make_axes_locatable(ax)
    axHistx = divider.append_axes(
        "top", 1.2, pad=0.2, sharex=ax, transform=ax.transAxes
    )
    h = field_props[0].binned_data.binned_data[0]
    axHistx.bar(
        be[:-1],
        h,
        width=np.diff(be),
        align="edge",
        color="lightgrey",
        rasterized=True,
    )

    plt.setp(axHistx.get_xticklabels(), visible=False)
    # Label only the min and max of the y-axis
    # max is rounded to the nearest 10
    maxRate = int(np.ceil(np.max(h) / 10.0) * 10)
    axHistx.set_ylim(0, maxRate)
    axHistx.set_yticks((0, maxRate))
    plt.show()


def plot_phase_v_position(
    field_props: list[FieldProps],
    ax=None,
    **kwargs,
):
    """
    Plot the phase of the LFP signal at each position in the field.

    Parameters
    ----------
    field_props : list[FieldProps]
        List of FieldProps objects containing run and LFP data.
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure and axes will be created.
    **kwargs : dict
        Additional keyword arguments for plotting.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """

    for field in field_props:
        fig, ax = plt.subplots()
        runs_pos = flatten_list(field.normalized_position)
        runs_phase = flatten_list(field.phase)
        runs_spikes = flatten_list(field.observed_spikes)
        idx = np.nonzero(np.array(runs_spikes))[0]
        ax.scatter(np.array(runs_pos)[idx], np.array(runs_phase)[idx], **kwargs)

        ax.set_xlabel("Position")
        ax.set_ylabel("Phase (radians)")
        plt.show()

    # return ax


def ratemap_line_graph(binned_data: BinnedData, ax=None, **kwargs) -> plt.Axes:
    """
    Plot a line graph of the rate map.

    Parameters
    ----------
    binned_data : BinnedData
        The binned data containing the rate map.
    **kwargs : dict
        Additional keyword arguments for plotting.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        fig, ax = plt.subplots()
    x = binned_data.bin_edges[0][:-1]
    y = binned_data.binned_data[0]
    ax.plot(x, y, **kwargs)
    ax.set_xlabel("Position (cm)")
    ax.set_ylabel("Firing Rate (Hz)")
    return ax


def add_fields_to_line_graph(f_props: list[FieldProps], ax=None) -> plt.Axes:
    """
    Add field boundaries to a line graph of the rate map.

    Parameters
    ----------
    f_props : list[FieldProps]
        List of FieldProps containing field information.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the field boundaries added.
    """
    ax = ratemap_line_graph(f_props[0].binned_data, ax=ax)

    for f in f_props:
        xmin = f.binned_data.bin_edges[0][f.slice[0].start]
        xmax = f.binned_data.bin_edges[0][f.slice[0].stop]
        ax.axvspan(xmin, xmax, alpha=0.3, label=f"{f.label}")

    return ax


def plot_lfp_and_spikes_per_run(f_props: list[FieldProps]) -> plt.Axes:
    """
    Plot the LFP and spikes per run.

    Parameters
    ----------
    f_props : list[FieldProps]
        List of FieldProps containing field information.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    for f in f_props:
        plt.figure()
        nrows = np.ceil(len(f.runs) / 2).astype(int)
        plt.subplot(nrows, 2, 1)
        for i, r in enumerate(f.runs):
            plt.subplot(nrows, 2, i + 1)
            t = np.linspace(
                r.lfp.slice.start / r.lfp.sample_rate,
                r.lfp.slice.stop / r.lfp.sample_rate,
                len(r.lfp.phase),
            )
            plt.plot(t, r.lfp.filtered_signal, label=f"Run {r.label}")
            y = np.interp(r.lfp.spike_times, t, r.lfp.filtered_signal)
            plt.plot(r.lfp.spike_times, y, "ro")
            ax = plt.gca()
            ax.set_xticklabels("")
            ax.set_yticklabels("")
            ax.legend()

    return ax


def plot_lfp_segment(field: FieldProps, lfp_sample_rate: int = 250):
    """
    Plot the lfp segments for a series of runs through a field including
    the spikes emitted by the cell.
    """
    assert hasattr(field.runs[0], "lfp")

    n_rows = 3
    n_cols = np.ceil(len(field.runs) / n_rows).astype(int)
    fig = plt.figure()
    subfigs = fig.subfigures(
        1,
        1,
    )

    ax = np.ravel(subfigs.subplots(n_rows, n_cols))
    for i_run, run in enumerate(field.runs):
        sig = run.lfp.filtered_signal.ravel()
        t = np.linspace(
            run.lfp.slice.start / lfp_sample_rate,
            run.lfp.slice.stop / lfp_sample_rate,
            len(sig),
        )
        ax[i_run].plot(t, sig)
        spike_phase_pos = np.interp(
            run.lfp.spike_times, t, run.lfp.filtered_signal.ravel()
        )
        ax[i_run].plot(run.lfp.spike_times, spike_phase_pos, "ro")
    plt.show()


def plot_lfp_run(run: RunProps, **kwargs):
    """
    Plot the lfp segment for a single run through a field including
    the spikes emitted by the cell.

    Notes
    -----
    There are very small inaccuracies here due to the way the timebase
    is being created from the slice belonging to the run and the way
    the indexing is being done by repeating the indices (repeat_ind)
    of the spike counts binned wrt the LFP sample rate. This shouldn;t
    matter for purposes of plotting - it's only when you zoom in a lot
    that you can see the diffferences between this and the actual spike
    times etc (if you can be arsed to plot them)
    """

    assert hasattr(run, "lfp")
    cmap = kwargs.get("cmap", "tab10")

    fig = plt.figure()
    ax = fig.add_subplot(111)
    # create a colormap for the cycle labels
    colours = run.lfp.cycle_label[0]
    sig = run.lfp.filtered_signal[0]
    t = run.lfp.time
    ax.plot(t, sig.data, color="lightgrey")
    colored_line(t, sig, colours, ax=ax, cmap=cmap)
    inds = repeat_ind(run.lfp.spike_count.ravel().data)
    spike_amp = np.take(sig, inds)
    spike_times = np.take(t, inds)
    ax.plot(spike_times, spike_amp, "ro")
    return ax


def plot_lfp_and_mean_spiking_phase(run: RunProps, **kwargs):
    """
    Plot the lfp segment for a single run through a field including
    the spikes emitted by the cell and the mean spiking phase for each cycle.

    Parameters
    ----------
    run : RunProps
        The run to plot.
    **kwargs : dict
        Additional keyword arguments for plotting.
        Valid entries:
        colour - bool
            whether to have coloured circles for the mean phase of spiking
            or a black line and faded grey lines for all other spikes. Default is False.

    """

    assert hasattr(run, "lfp")
    # parse kwargs
    # plot the mean spikes in colour or black
    colour = kwargs.get("colour", False)
    # colour all spikes in colour or black
    colour_all = kwargs.get("colour_all", False)
    circ_cmap = kwargs.get("circ_cmap", "hsv")
    marker = kwargs.get("marker", "|")
    # line width for the mean spikes and all spikes
    mean_lw = kwargs.get("mean_lw", 5)
    spike_lw = kwargs.get("spike_lw", 2)

    # hard-code some plotting stuff
    norm = colours.Normalize(-np.pi, np.pi, False)

    _, (ax0, ax) = plt.subplots(2, 1, figsize=(12, 12))

    ax0.plot(
        run.parent.binned_data.bin_edges[0][:-1],
        run.parent.binned_data.binned_data[0],
        lw=3,
        c="k",
    )
    ax0.set_xticklabels([])
    ax0.spines["left"].set_visible(False)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_yticklabels([])
    ax0.set_yticks([])

    sig = run.lfp.filtered_signal[0]
    t = run.lfp.time

    # plot the band-pass filtered LFP
    # ax.plot(t, sig.data, color="lightgrey", lw=4, zorder=0)
    # debugging - plot lfp line coloured by phase
    if colour_all:
        colored_line(
            t,
            sig.data,
            np.ravel(run.lfp.phase),
            ax,
            cmap="hsv",
            norm=colours.Normalize(-np.pi, np.pi, False),
        )
    else:
        ax.plot(t, sig.data, color="lightgrey", lw=4, zorder=0)

    # get the minima of the filtered signal to show where theta cycles begin/ end
    minima = argrelextrema(run.lfp.filtered_signal.ravel(), np.less)[0]
    ax.vlines(
        run.lfp.time[minima],
        np.nanmin(run.lfp.filtered_signal),
        np.nanmax(run.lfp.filtered_signal),
        color="r",
        alpha=0.4,
    )

    # Plot all the spikes in the run and colour them by phase if colour_all is True
    spike_times = run.lfp.spiking_var("time")
    spike_amp = run.lfp.spiking_var("filtered_signal")
    if colour_all:
        spike_phase = run.lfp.spiking_var("phase")
        ax.scatter(
            spike_times,
            spike_amp,
            c=spike_phase,
            cmap=circ_cmap,
            norm=norm,
            marker=marker,
            s=1550,
            # alpha=0.25,
            zorder=2,
            lw=spike_lw,
        )
    else:
        ax.scatter(
            spike_times,
            spike_amp,
            color="k",
            marker=marker,
            s=1550,
            alpha=0.25,
            zorder=2,
            lw=spike_lw,
        )
    mean_phase = run.lfp.mean_spiking_var("phase")
    mean_phase_time = run.lfp.mean_spiking_var("time")
    # these times are means based on spiking events and so
    # may not have a direct corresponding value in the time array
    # t so lets figure out which index is the closest
    nearest_y = np.interp(mean_phase_time, t, sig.data)
    if colour:
        # plot mean (phase) spikes coloured by LFP phase value
        scat = ax.scatter(
            x=np.ravel(mean_phase_time),
            y=nearest_y,
            c=np.ravel(mean_phase),
            marker=marker,
            s=1220,
            lw=mean_lw,
            cmap=circ_cmap,
            zorder=3,
            norm=norm,
        )
        cbar = plt.colorbar(
            scat,
            ax=ax,
            orientation="horizontal",
            pad=0.2,
            ticks=[-np.pi, 0, np.pi],
            shrink=0.8,
        )
        cbar.set_label("Mean spiking phase (radians)", fontsize=18)
        cbar.ax.set_xticklabels(["-π", "0", "π"])

    else:
        # plot mean (phase) spikes in black/ grey
        scat = ax.scatter(
            x=np.ravel(mean_phase_time),
            y=nearest_y,
            s=1550,
            color="k",
            zorder=3,
            marker=marker,
            lw=mean_lw,
        )
    ax.set_yticks([])
    min_run = np.min(run.xy[0, :])
    max_run = np.max(run.xy[0, :])
    zoom_effect(
        ax0,
        ax,
        (min_run, max_run),
        (run.lfp.spike_times[0], run.lfp.spike_times[-1]),
    )
    ax.set_xlim(run.lfp.spike_times[0], run.lfp.spike_times[-1])
    ax.set_xlabel("Time (s)", fontsize=18)

    return ax


def add_colorwheel_to_fig(ax):
    """
    Add a colorwheel to the given axis.

    """
    assert ax.name == "polar"
    ax._direction = 2 * np.pi
    norm = matplotlib.colors.Normalize(0, 2 * np.pi)
    steps = 2056
    cmap = matplotlib.colormaps["hsv"]
    cmap.N = steps
    cb = matplotlib.colorbar.ColorbarBase(
        ax, cmap=cmap, norm=norm, orientation="horizontal"
    )
    cb.outline.set_visible(False)
    ax.set_axis_off()
    ax.set_rlim([-1, 1])
    return ax


# TODO: Check this works with 1- and 2-D data
def plot_spikes_in_runs_per_field(
    field_label: np.ndarray,
    run_starts: np.ndarray,
    run_ends: np.ndarray,
    spikes_in_time: np.ndarray,
    ttls_in_time: np.ndarray | None = None,
    **kwargs,
):
    """
    Debug plotting to show spikes per run per field found in the ratemap
    as a raster plot

    Parameters
    ----------
    field_label : np.ndarray
        The field labels for each position bin a vector
    run_starts, : np.ndarray
        The start indices of each run (vectors)
    run_ends : np.ndarray
            The stop indices of each run (vectors)
    spikes_in_time : np.ndarray
        The number of spikes in each position bin (vector)
    ttls_in_time : np.ndarray
        TTL occurences in time (vector)

    **kwargs
        separate_plots : bool
            If True then each field will be plotted in a separate figure
        single_axes : bool
            If True will plot all the runs/ spikes in a single axis with fields delimited by horizontal lines

    Returns
    -------
    fig, axes : tuple
        The figure and axes objects
    """
    spikes_in_time = np.ravel(spikes_in_time)
    if ttls_in_time:
        assert len(spikes_in_time) == len(ttls_in_time)
    run_start_stop_idx = np.array([run_starts, run_ends]).T
    run_field_id = field_label[run_start_stop_idx[:, 0]]
    runs_per_field = np.histogram(run_field_id, bins=range(1, max(run_field_id) + 2))[0]
    max_run_len = np.max(run_start_stop_idx[:, 1] - run_start_stop_idx[:, 0])
    all_slices = np.array([slice(r[0], r[1]) for r in run_start_stop_idx])
    # create the figure window first then do the iteration through fields etc
    master_raster_arr = []
    # a grey colour for the background i.e. how long the run was
    grey = np.array([0.8627, 0.8627, 0.8627, 1])
    # iterate through each field then pull out the
    max_spikes = np.nanmax(spikes_in_time).astype(int) + 1
    orig_cmap = matplotlib.colormaps["spring"].resampled(max_spikes)
    cmap = orig_cmap(np.linspace(0, 1, max_spikes))
    cmap[0, :] = grey
    newcmap = ListedColormap(cmap)
    # some lists to hold the outputs
    # spike count for each run through the field
    master_raster_arr = []
    # list for count of total number of spikes per field
    spikes_per_run = []
    # counts of ttl puleses emitted during each run
    if ttls_in_time is not None:
        ttls_per_field = []
    # collect all the per field spiking, ttls etc first then plot
    # in a separate iteration
    for i, field_id in enumerate(np.unique(run_field_id)):
        # create a temporary array to hold the raster for this fields runs
        raster_arr = np.zeros(shape=(runs_per_field[i], max_run_len)) * np.nan
        ttl_arr = np.zeros(shape=(runs_per_field[i], max_run_len)) * np.nan
        # get the indices into the time binned spikes of the runs
        i_field_slices = all_slices[run_field_id == field_id]
        # breakpoint()
        for j, s in enumerate(i_field_slices):
            i_run_len = s.stop - s.start
            raster_arr[j, 0:i_run_len] = spikes_in_time[s]
            if ttls_in_time is not None:
                ttl_arr[j, 0:i_run_len] = ttls_in_time[s]
        spikes_per_run.append(int(np.nansum(raster_arr)))
        if ttls_in_time:
            ttls_per_field.append(ttl_arr)
        master_raster_arr.append(raster_arr)

    if "separate_plots" in kwargs.keys():
        for i, field_id in enumerate(np.unique(run_field_id)):
            _, ax = plt.subplots(1, 1)
            ax.imshow(master_raster_arr[i], cmap=newcmap, aspect="auto")
            ax.axes.get_xaxis().set_ticks([])
            ax.axes.get_yaxis().set_ticks([])
            ax.set_ylabel(f"Field {field_id}")
    elif "single_axes" in kwargs.keys():
        # deal with master_raster_arr here
        _, ax = plt.subplots(1, 1)
        if ttls_in_time:
            ttls = np.array(flatten_list(ttls_per_field))
            ax.imshow(ttls, cmap=matplotlib.colormaps["bone"])
        spiking_arr = np.array(flatten_list(master_raster_arr))
        ax.imshow(spiking_arr, cmap=newcmap, alpha=0.6)
        ax.axes.get_xaxis().set_ticks([])
        ax.axes.get_yaxis().set_ticks([])
        ax.hlines(np.cumsum(runs_per_field)[:-1], 0, max_run_len, "regressor")
        ax.set_xlim(0, max_run_len)
        ytick_locs = np.insert(np.cumsum(runs_per_field), 0, 0)
        ytick_locs = np.diff(ytick_locs) // 2 + ytick_locs[:-1]
        ax.set_yticks(ytick_locs, list(map(str, np.unique(run_field_id))))
        ax.set_ylabel("Field ID", rotation=90, labelpad=10)
        ax.set_xlabel("Time (s)")
        ax.set_xticks([0, max_run_len], ["0", f"{(max_run_len) / 50:.2f}"])
        axes2 = ax.twinx()
        axes2.set_yticks(ytick_locs, list(map(str, spikes_per_run)))
        axes2.set_ylim(ax.get_ylim())
        axes2.set_ylabel("Spikes per field", rotation=270, labelpad=10)


def plot_regressor(
    regressor: str,
    vals: np.ndarray,
    pha: np.ndarray,
    result: CircStatsResults | None = None,
    ax=None,
    **kwargs,
):
    """
    Plot the regressor against the phase

    Parameters
    ----------
    regressor : str
        The regressor to plot
    vals : np.ndarray
        The values of the regressor - pos_d etc
    pha : np.ndarray
        The phase values
    ax : matplotlib.axes.Axes
        The axes to plot on

    Returns
    -------
    ax : matplotlib.axes.Axes
        The axes with the plot
    """
    subaxis_title_fontsize = 10
    col = kwargs.get("col", "k")
    ms = kwargs.get("ms", 3)

    if ax is None:
        fig = plt.figure(figsize=(3, 5))
        ax = fig.add_subplot(111)

    slope = result.slope if result is not None else 0
    intercept = result.intercept if result is not None else 0

    mm = (0, -4 * np.pi, -2 * np.pi, 2 * np.pi, 4 * np.pi)

    for m in mm:
        ax.plot(
            (-1, 1),
            (-slope + intercept + m, slope + intercept + m),
            "r",
            lw=3,
            zorder=2,
        )
        ax.plot(vals, pha + m, ".", c=col, ms=ms, zorder=1)

    ax.set_xlim(-1, 1)
    xtick_locs = np.linspace(-1, 1, 3)
    ax.set_xticks(xtick_locs, list(map(str, xtick_locs)))
    ax.set_yticks(sorted(mm), ["-4π", "-2π", "0", "2π", "4π"])
    ax.set_ylim(-2 * np.pi, 4 * np.pi)
    title_str0 = f"{regressor} vs phase: slope = {slope:.2f}"
    title_str1 = f"\nintercept = {intercept:.2f}"
    if result is not None:
        title_str2 = f"\np_shuffled = {result.p_shuffled:.2f}"
    else:
        title_str2 = ""
    title_str = title_str0 + title_str1 + title_str2
    ax.set_title(title_str, fontsize=subaxis_title_fontsize)
    ax.set_ylabel("Phase", fontsize=subaxis_title_fontsize)
    ax.set_xlabel("Normalised position", fontsize=subaxis_title_fontsize)

    return ax
