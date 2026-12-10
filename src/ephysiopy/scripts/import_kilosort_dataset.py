import argparse
from pathlib import Path

from spikeinterface.exporters import export_to_phy
from spikeinterface.extractors import read_kilosort_as_analyzer

parser = argparse.ArgumentParser()
parser.add_argument(
    "-k",
    "--kilosort_location",
    type=str,
    default="all",
    help="the path to the KiloSort data",
    required=True,
)

args = parser.parse_args()

k_path = Path(args.kilosort_location)

assert k_path.exists(), f"Recording location {k_path} does not exist."

sorting_analyzer = read_kilosort_as_analyzer(k_path)

sorting_analyzer.compute(
    {
        "unit_locations": {},
        "correlograms": {},
        "template_similarity": {},
        "isi_histograms": {},
        "template_metrics": {"include_multi_channel_metrics": True},
        "quality_metrics": {},
    }
)
analyzer_path = k_path / "spikeinterface" / "analyzer"
analyzer_path.mkdir(parents=True, exist_ok=True)

sorting_analyzer.save_as(
    format="binary_folder",
    folder=analyzer_path,
)

choice = input("Export analyzer to phy friendly format? (y/n): ").strip().lower()
if choice == "y":
    export_to_phy(
        sorting_analyzer,
        output_folder=analyzer_path / "phy",
    )
