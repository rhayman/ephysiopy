import argparse
from pathlib import Path

import matplotlib.pylab as plt
import spikeinterface.extractors as se
import spikeinterface.full as si
from spikeinterface.sortingcomponents.peak_detection import detect_peaks
from spikeinterface.sortingcomponents.peak_localization import localize_peaks

job_kwargs = {"progress_bar": True, "n_jobs": -1, "chunk_duration": "5s"}
si.set_global_job_kwargs(**job_kwargs)


# 1) highpass filter and remove bad channels
def hp_filter_and_detect_bad(raw_recording, freq_min=300):
    """
    Apply a bandpass filter and remove bad channels from the recording.

    Returns
    -------
    filtered_recording : RecordingExtractor
        The filtered recording with bad channels removed.
    bad_channel_ids : list
        List of bad channel IDs.
    channel_labels : list
        List of channel labels corresponding to the bad channels.

    Notes
    -----
    bad_channel_ids looks like:

    array(['AP191', 'AP355', 'AP356', 'AP357', 'AP358', 'AP359', 'AP360',
       'AP361', 'AP362', 'AP363', 'AP364', 'AP365', 'AP366', 'AP367',
       'AP368', 'AP369', 'AP370', 'AP371', 'AP372', 'AP373', 'AP374',
       'AP375', 'AP376', 'AP377', 'AP378', 'AP379', 'AP380', 'AP381',
       'AP382', 'AP383'], dtype='<U64')
    """
    # Apply bandpass filter
    filtered_recording = si.highpass_filter(raw_recording, freq_min=freq_min)

    # Detect and remove bad channels
    bad_channel_ids, channel_labels = si.detect_bad_channels(
        recording=filtered_recording
    )

    return filtered_recording, bad_channel_ids, channel_labels


# 2) phase shift to account for timing differences and median common reference
def phase_shift_and_reference(raw_recording):
    """
    Apply phase shift and common reference to the recording.
    """
    # Apply phase shift
    phase_shifted_recording = si.phase_shift(raw_recording)

    # Apply common reference
    referenced_recording = si.common_reference(
        phase_shifted_recording, operator="median", reference="global"
    )

    return referenced_recording


# 3) show the changes to the data following the above steps
def show_preprocessed_recording(raw_recording, highpass_filtered, phase_shifted):
    """
    Display the preprocessed recording.
    """
    _, axs = plt.subplots(ncols=3, figsize=(20, 10))

    si.plot_traces(raw_recording, backend="matplotlib", clim=(-50, 50), ax=axs[0])
    si.plot_traces(highpass_filtered, backend="matplotlib", clim=(-50, 50), ax=axs[1])
    si.plot_traces(phase_shifted, backend="matplotlib", clim=(-50, 50), ax=axs[2])
    for i, label in enumerate(("raw", "highpass", "phase_shifted")):
        axs[i].set_title(label)

    plt.show()


def peak_detect_and_localize(rec):
    """
    Detect peaks and localize with a view to deciding if we need to apply motion
    correction
    """
    noise_levels_int16 = si.get_noise_levels(rec, return_in_uV=False)
    method_kwargs = {
        "noise_levels": noise_levels_int16,
        "detect_threshold": 5,
        "radius_um": 50.0,
    }
    peaks = detect_peaks(
        rec,
        method="locally_exclusive",
        method_kwargs=method_kwargs,
    )
    peak_locations = localize_peaks(
        rec,
        peaks,
        method="center_of_mass",
        method_kwargs={"radius_um": 50.0},
    )
    fs = rec.sampling_frequency
    _, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(
        peaks["sample_index"] / fs,
        peak_locations["y"],
        color="k",
        marker=".",
        alpha=0.002,
    )
    plt.show()


my_pipeline = {
    "motion_correction": {
        "preset": "kilosort_like",
        # "chunk_duration": 10.0,
        # "max_translation_um": 50.0,
        # "max_rotation_deg": 5.0,
    },
    "postprocessing": {
        "random_spikes": {},
        "noise_levels": {},
        "templates": {},
        "unit_locations": {"method": "center_of_mass"},
        "spike_amplitudes": {},
        "correlograms": {},
    },
}
parser = argparse.ArgumentParser()
parser.add_argument(
    "-r",
    "--recording_location",
    type=str,
    default="all",
    help="the path to the recording location",
    required=True,
)
parser.add_argument(
    "-s",
    "--stream_name",
    type=str,
    help="the name of the stream to process",
)
args = parser.parse_args()

assert Path(args.recording_location).exists(), (
    f"Recording location {args.recording_location} does not exist."
)

# get the available streams - first item in the list is the
# string names, second is the integer index of the stream
streams = se.get_neo_streams("openephysbinary", Path(args.recording_location))
options = streams[0]

for i, option in enumerate(options):
    print(f"{i}: {option}")

while True:
    choice = input(
        f"Select an option (0-{len(options) - 1}): ".format(len(options))
    ).strip()
    if choice.isdigit() and 0 <= int(choice) <= len(options) - 1:
        selected = options[int(choice)]
        print(f"You selected: {selected}")
        break
    print("Invalid selection, try again.")

rec = si.read_openephys(Path(args.recording_location), stream_name=selected)

filtered_rec, bad_channel_ids, channel_labels = hp_filter_and_detect_bad(rec)

# save the bad channel ids to disk
bads = [int(ch.strip("AP")) for ch in bad_channel_ids]

with open(
    Path(args.recording_location)
    / Path("spikeinterface")
    / Path("preprocess")
    / Path("bad_channels.txt"),
    "w",
) as f:
    f.write("[")
    for ch in bads:
        f.writelines(f"{ch}, ")
    f.write("]")

preprocessed_rec = phase_shift_and_reference(filtered_rec)

show_preprocessed_recording(rec, filtered_rec, preprocessed_rec)

peak_detect_and_localize(rec)

choice = input("Motion correct recording (y/n)? ").strip().lower()

rec_corrected = preprocessed_rec

if choice == "y" or choice == "n":
    if choice == "y":
        rec_corrected = si.correct_motion(
            recording=preprocessed_rec,
            preset=my_pipeline["motion_correction"]["preset"],
        )
else:
    print("Invalid selection, try again.")


to_save = input("Save the preprocessed recording (y/n)?")

if to_save == "y":
    # save the preprocessed recording
    print(
        f"Saving the preprocessed recording to {Path(args.recording_location) / Path('spikeinterface')}"
    )

    base_folder = Path(args.recording_location) / "spikeinterface"

    rec = rec_corrected.save(
        folder=base_folder / "preprocess", format="binary", overwrite=True, **job_kwargs
    )
