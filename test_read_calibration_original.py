
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from tkinter import Tk, filedialog
from scipy.signal import find_peaks

import calibration_engine as original
import calibration_engine_v2 as new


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
# Select an existing MAT recording
root = Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select an EMG calibration recording",
    filetypes=[("MAT files", "*.mat")]
)

if not file_path:
    print("No file selected.")
    raise SystemExit

data = loadmat(file_path)

emg = np.asarray(data["emgRaw"], dtype=float)
fs = float(np.asarray(data["fs_EMG"]).squeeze())
protocol = np.asarray(data["protocol"]).ravel().astype(int)

print(f"\nRecording: {file_path}")
print(f"Duration: {emg.shape[1] / fs:.2f} s")
print(f"Sampling frequency: {fs} Hz")
print(f"Protocol: {protocol}")

# Run both algorithms on exactly the same signal
results = {}

for name, engine in [
    ("Original", original),
    ("New V2", new)
]:
    results[name] = run_test(engine, emg, protocol, fs)

    r = results[name]
    print(f"\n{name}:")
    print(f"Detected movements: {r['count']} / {len(protocol)}")
    print(f"ECR channel: {r['ecr']}")
    print(f"FCR channel: {r['fcr']}")
# Analyse the longest activation detected by V2
aux_v2 = results["New V2"]["aux"]

if aux_v2:
    analyze_longest_burst(aux_v2, fs)

# Compare envelopes and thresholds
fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)

for ax, name in zip(axes, ["Original", "New V2"]):
    aux = results[name]["aux"]
    if not aux:
        ax.set_title(f"{name}: no plot data")
        continue

    t = np.arange(len(aux["env_mean"])) / fs
    ax.plot(t, aux["env_mean"], label="Mean RMS envelope")

    if name == "Original":
        ax.axhline(
            aux["threshold"],
            color="red",
            linestyle="--",
            label="Threshold"
        )
    else:
        ax.axhline(
            aux["upper_threshold"],
            color="red",
            linestyle="--",
            label="Upper threshold"
        )
        ax.axhline(
            aux["lower_threshold"],
            color="green",
            linestyle="--",
            label="Lower threshold"
        )

    for on, off in zip(aux["onsets"], aux["offsets"]):
        ax.axvspan(on, off, alpha=0.2, color="green")

    ax.set_title(
        f"{name}: {results[name]['count']} movements detected"
    )
    ax.set_ylabel("Amplitude (mV)")
    ax.legend()
    ax.grid(True)

axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.show()
