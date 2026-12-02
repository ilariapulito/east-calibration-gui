import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from tkinter import Tk, filedialog
from scipy.signal import find_peaks

import calibration_engine as original
import calibration_engine_v2 as new
import os


def run_test(engine, emg, protocol, fs):
    try:
        ecr, fcr, aux = engine.run_read_calibration(
            emg_raw_16ch=emg,
            protocol=protocol,
            fs=fs
        )
        return {
            "count": len(aux["onsets"]),
            "ecr": ecr + 1,
            "fcr": fcr + 1,
            "aux": aux
        }

    except engine.MovementMismatchError as e:
        return {
            "count": e.detected_count,
            "ecr": None,
            "fcr": None,
            "aux": e.aux_plot_data
        }

def analyze_longest_burst(aux, fs):
    """
    Analyses the longest V2 activation to identify
    local peaks and valleys. Does NOT split the burst.
    """

    env = aux["env_mean"]
    onsets = (np.asarray(aux["onsets"]) * fs).astype(int)
    offsets = (np.asarray(aux["offsets"]) * fs).astype(int)

    if len(onsets) == 0:
        print("No bursts available for analysis.")
        return

    durations = offsets - onsets
    idx = int(np.argmax(durations))

    start = onsets[idx]
    end = offsets[idx]

    segment = env[start:end]
    duration = (end - start) / fs

    print("\n--- LONGEST V2 BURST ANALYSIS ---")
    print(f"Burst duration: {duration:.1f} s")

    # Detect local maxima
    prominence = 0.10 * (np.max(segment) - np.min(segment))

    peaks, _ = find_peaks(
        segment,
        distance=int(0.25 * fs),
        prominence=prominence
    )

    print(f"Local peaks found: {len(peaks)}")

    peak_values = segment[peaks]

    for i, (p, value) in enumerate(zip(peaks, peak_values)):
        print(
            f"Peak {i+1}: time={(start+p)/fs:.3f} s, "
            f"amplitude={value:.2f}"
        )

    # Find the minimum between consecutive peaks
    valleys = []

    for i in range(len(peaks) - 1):
        left = peaks[i]
        right = peaks[i+1]

        valley = left + np.argmin(segment[left:right+1])
        valley_value = segment[valley]

        smaller_peak = min(segment[left], segment[right])
        depth = (
            (smaller_peak - valley_value) / smaller_peak * 100
            if smaller_peak > 0 else 0
        )

        valleys.append(valley)

        print(
            f"Valley {i+1}: time={(start+valley)/fs:.3f} s, "
            f"amplitude={valley_value:.2f}, "
            f"relative drop={depth:.1f}%"
        )

    # Plot the longest burst
    t = np.arange(start, end) / fs

    plt.figure(figsize=(13, 5))
    plt.plot(t, segment, label="Mean RMS envelope")

    plt.axhline(
        aux["upper_threshold"],
        color="red",
        linestyle="--",
        label="Upper threshold"
    )

    plt.axhline(
        aux["lower_threshold"],
        color="green",
        linestyle="--",
        label="Lower threshold"
    )

    plt.scatter(
        t[peaks],
        segment[peaks],
        color="red",
        marker="o",
        label="Local peaks"
    )

    if valleys:
        plt.scatter(
            t[valleys],
            segment[valleys],
            color="orange",
            marker="v",
            label="Valleys"
        )

    plt.title("Detailed analysis of longest V2 activation")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (mV)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Plot the 16 filtered EMG channels during the same burst
    emg_filt = aux["emg_filt_16ch"]

    fig, axes = plt.subplots(
        16, 1,
        figsize=(14, 18),
        sharex=True
    )

    for ch, ax in enumerate(axes):
        ax.plot(t, emg_filt[ch, start:end])
        ax.set_ylabel(f"Ch {ch+1}")
        ax.grid(True)

    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Filtered EMG signals - Longest V2 activation")
    plt.tight_layout()
    plt.show()


def plot_channel_energies(aux, ecr_channel, fcr_channel, filename):
    """Plot the ECR and FCR activation energies for all 16 channels."""
    if "ch_energies_ecr" not in aux or "ch_energies_fcr" not in aux:
        print("Channel energies are not available for this recording.")
        return

    energy_ecr = np.asarray(aux["ch_energies_ecr"], dtype=float)
    energy_fcr = np.asarray(aux["ch_energies_fcr"], dtype=float)

    channels = np.arange(1, len(energy_ecr) + 1)
    width = 0.38

    fig, ax = plt.subplots(figsize=(13, 6))
    bars_ecr = ax.bar(
        channels - width / 2, energy_ecr, width,
        color="green", alpha=0.75, label="ECR (extension)"
    )
    bars_fcr = ax.bar(
        channels + width / 2, energy_fcr, width,
        color="red", alpha=0.70, label="FCR (flexion)"
    )

    # Outline the channels selected by V2 (channel numbers are 1-based here).
    if ecr_channel is not None and 1 <= ecr_channel <= len(bars_ecr):
        bars_ecr[ecr_channel - 1].set_edgecolor("black")
        bars_ecr[ecr_channel - 1].set_linewidth(2.5)
    if fcr_channel is not None and 1 <= fcr_channel <= len(bars_fcr):
        bars_fcr[fcr_channel - 1].set_edgecolor("black")
        bars_fcr[fcr_channel - 1].set_linewidth(2.5)

    ax.set_xticks(channels)
    ax.set_xlabel("EMG channel")
    ax.set_ylabel("Cumulative squared RMS envelope energy")
    ax.set_title(
        f"{filename} - V2 channel selection\n"
        f"Selected ECR: Ch{ecr_channel} | Selected FCR: Ch{fcr_channel}"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plt.show()


# Select folder containing all EMG recordings
root = Tk()
root.withdraw()

folder_path = filedialog.askdirectory(
    title="Select folder containing EMG calibration recordings"
)

if not folder_path:
    print("No folder selected.")
    raise SystemExit

# Find all calibration recordings
mat_files = sorted([
    f for f in os.listdir(folder_path)
    if f.endswith(".mat") and "lecture_calib_run" in f
])

if not mat_files:
    print("No calibration recordings found.")
    raise SystemExit

print(f"\nFound {len(mat_files)} recordings.")

# Store comparison results
comparison = []

# Process every recording with both algorithms
for filename in mat_files:

    file_path = os.path.join(folder_path, filename)
    data = loadmat(file_path)

    emg = np.asarray(data["emgRaw"], dtype=float)
    fs = float(np.asarray(data["fs_EMG"]).squeeze())
    protocol = np.asarray(data["protocol"]).ravel().astype(int)

    expected = len(protocol)

    print(f"\nProcessing {filename}...")

    # Original algorithm
    result_original = run_test(original, emg, protocol, fs)

    # New V2 algorithm
    result_v2 = run_test(new, emg, protocol, fs)

    # Show channel-energy comparison for recording 05 only
    if "lecture_calib_run_05" in filename and result_v2["ecr"] is not None:
        plot_channel_energies(
            result_v2["aux"],
            result_v2["ecr"],
            result_v2["fcr"],
            filename
        )

    comparison.append({
        "Recording": filename,
        "Expected": expected,
        "Original": result_original["count"],
        "V2": result_v2["count"],
        "Original ECR": result_original["ecr"],
        "Original FCR": result_original["fcr"],
        "V2 ECR": result_v2["ecr"],
        "V2 FCR": result_v2["fcr"],
    })

# Print comparison table
print("\n" + "=" * 110)
print("EMG READ CALIBRATION - ORIGINAL vs V2")
print("=" * 110)

header = (
    f"{'Recording':<38}"
    f"{'Expected':>9}"
    f"{'Original':>10}"
    f"{'V2':>7}"
    f"{'Orig ECR':>10}"
    f"{'Orig FCR':>10}"
    f"{'V2 ECR':>9}"
    f"{'V2 FCR':>9}"
)

print(header)
print("-" * 110)

for r in comparison:
    print(
        f"{r['Recording']:<38}"
        f"{r['Expected']:>9}"
        f"{r['Original']:>10}"
        f"{r['V2']:>7}"
        f"{str(r['Original ECR']):>10}"
        f"{str(r['Original FCR']):>10}"
        f"{str(r['V2 ECR']):>9}"
        f"{str(r['V2 FCR']):>9}"
    )

print("=" * 110)

# Calculate overall detection accuracy
original_correct = sum(
    r["Original"] == r["Expected"] for r in comparison
)

v2_correct = sum(
    r["V2"] == r["Expected"] for r in comparison
)

print(f"\nOriginal: {original_correct}/{len(comparison)} recordings detected correctly.")
print(f"V2:       {v2_correct}/{len(comparison)} recordings detected correctly.")
