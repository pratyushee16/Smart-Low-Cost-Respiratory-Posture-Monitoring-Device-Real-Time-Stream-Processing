#!/usr/bin/env python3
"""
Smart Low-Cost Respiratory & Posture Monitoring Device
Single-file implementation (IMU + respiratory sensor) with realtime processing,
simple posture detection rules, respiratory-rate estimation, MQTT streaming and CSV logging.

Author: ChatGPT (provided to user)
Notes:
 - Hardware assumed:
    * MPU6050 (I2C) for accelerometer + gyro (or any I2C IMU with similar read API)
    * ADS1115 ADC reading analog respiratory sensor (e.g., strain sensor/belt)
 - If hardware not present, use simulated mode (--simulate).
 - Adjust thresholds and calibration for your device placement.
"""
import time
import math
import csv
import argparse
import threading
import queue
from collections import deque
from datetime import datetime

# sensor libs (optional)
SIMULATE = False
try:
    import smbus2
    from adafruit_ads1x15.analog_in import AnalogIn
    import adafruit_ads1x15.ads1115 as ADS
    import board
    import busio
    ADS_LIB_AVAILABLE = True
except Exception:
    ADS_LIB_AVAILABLE = False

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except Exception:
    MQTT_AVAILABLE = False

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

# -------------------- Configuration --------------------
IMU_I2C_ADDR = 0x68   # typical MPU6050
ADS_I2C_ADDR = 0x48   # typical ADS1115
SAMPLE_HZ = 50               # IMU sample rate (Hz)
RESP_SAMPLE_HZ = 50          # respiratory sensor sampling rate (Hz)
WINDOW_SECONDS = 6           # sliding window for posture features
RESP_WINDOW_SECONDS = 30     # buffer for respiratory rate estimation
MQTT_BROKER = "test.mosquitto.org"
MQTT_PORT = 1883
MQTT_TOPIC = "devices/resp_posture/telemetry"

CSV_LOGFILE = "resp_posture_log.csv"

# Posture thresholds (tweak per placement)
PITCH_UPRIGHT_MIN = -15     # degrees
PITCH_UPRIGHT_MAX = 15
PITCH_SLOUCHED_MIN = 16
PITCH_SLOUCHED_MAX = 60
PITCH_LYING_MIN = 61

# Respiratory estimation params
RESP_PEAK_PROMINENCE = 0.05  # relative to normalized signal
RESP_MIN_BREATH_INTERVAL = 0.8  # sec (max 75 bpm lower bound)

# -------------------- Utilities --------------------
def now_ts():
    return datetime.utcnow().isoformat() + "Z"

def lowpass_filter(data, fs, cutoff=5.0, order=4):
    b, a = butter(order, cutoff / (0.5 * fs), btype='low')
    return filtfilt(b, a, data)

def compute_pitch_roll_from_acc(ax, ay, az):
    # in degrees
    # pitch: rotation around x-axis (tilt forward/back)
    # roll: rotation around y-axis (tilt left/right)
    # formulas: pitch = atan2(-ax, sqrt(ay^2+az^2))
    #            roll  = atan2(ay, az)
    pitch = math.degrees(math.atan2(-ax, math.sqrt(ay * ay + az * az + 1e-9)))
    roll = math.degrees(math.atan2(ay, az + 1e-9))
    return pitch, roll

# -------------------- Mock / Hardware Interfaces --------------------
class SimulatedSensors:
    """Generate synthetic IMU and respiratory signals for testing."""
    def __init__(self, imu_hz=50, resp_hz=50):
        self.imu_hz = imu_hz
        self.resp_hz = resp_hz
        self.t0 = time.time()
        self._t = 0.0

    def read_imu(self):
        # simulate normal upright with small noise; add occasional slouch/lying events
        t = time.time() - self.t0
        # base accelerometer in g (assuming device oriented with z ~ +1g)
        # simulate small periodic movements
        ax = 0.01 * math.sin(0.5 * t) + np.random.normal(0, 0.01)
        ay = 0.01 * math.cos(0.33 * t) + np.random.normal(0, 0.01)
        az = 0.98 + 0.02 * math.sin(0.2 * t) + np.random.normal(0, 0.01)
        # occasionally simulate slouch after 30s
        if int(t) % 60 in range(30, 40):
            ax += 0.3  # forward tilt -> pitch increase
            az -= 0.2
        # convert to mg? we keep as g units
        gx, gy, gz = np.random.normal(0, 1, 3)  # dummy gyro
        return {"acc": (ax, ay, az), "gyro": (gx, gy, gz), "ts": time.time()}

    def read_resp(self):
        # sinusoidal breathing ~0.25 Hz (15 bpm) + noise; amplitude modulations
        t = time.time() - self.t0
        freq = 0.25 + 0.05 * math.sin(0.05 * t)
        amp = 0.5 + 0.1 * math.sin(0.1 * t)
        val = amp * math.sin(2 * math.pi * freq * t) + 0.05 * np.random.normal()
        # map to ADC-like range [-1,1]
        return {"val": val, "ts": time.time()}

class MPU6050Driver:
    """Minimal MPU6050 reader using smbus2 (simple implementation)."""
    def __init__(self, bus=1, addr=IMU_I2C_ADDR):
        self.addr = addr
        self.bus = smbus2.SMBus(bus)
        # wake up MPU6050
        try:
            self.bus.write_byte_data(self.addr, 0x6B, 0x00)
            time.sleep(0.05)
        except Exception as e:
            raise RuntimeError("MPU6050 init failed: " + str(e))

    def read_accel_gyro(self):
        # read 14 bytes starting at 0x3B
        data = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
        def twos(n): return n-65536 if n > 32767 else n
        ax = twos((data[0] << 8) | data[1]) / 16384.0
        ay = twos((data[2] << 8) | data[3]) / 16384.0
        az = twos((data[4] << 8) | data[5]) / 16384.0
        gx = twos((data[8] << 8) | data[9]) / 131.0
        gy = twos((data[10] << 8) | data[11]) / 131.0
        gz = twos((data[12] << 8) | data[13]) / 131.0
        return {"acc": (ax, ay, az), "gyro": (gx, gy, gz), "ts": time.time()}

class ADS1115Driver:
    """Minimal ADS1115 analog read wrapper (uses adafruit library)."""
    def __init__(self, i2c=None, addr=ADS_I2C_ADDR):
        if i2c is None:
            i2c = busio.I2C(board.SCL, board.SDA)
        self.ads = ADS.ADS1115(i2c, address=addr)
        self.chan = AnalogIn(self.ads, ADS.P0)  # channel 0

    def read(self):
        # returns raw voltage
        return {"val": self.chan.voltage, "ts": time.time()}

# -------------------- Processing Pipeline --------------------
class RealTimeProcessor:
    def __init__(self, imu_source, resp_source, sample_hz=SAMPLE_HZ, resp_hz=RESP_SAMPLE_HZ,
                 use_mqtt=False, mqtt_client=None):
        self.imu = imu_source
        self.resp = resp_source
        self.sample_hz = sample_hz
        self.resp_hz = resp_hz
        self.use_mqtt = use_mqtt and MQTT_AVAILABLE
        self.mqtt = mqtt_client
        self.running = False

        # buffers
        self.imu_window = deque(maxlen=int(WINDOW_SECONDS * self.sample_hz))
        self.resp_buffer = deque(maxlen=int(RESP_WINDOW_SECONDS * self.resp_hz))

        # logging
        self.csv_lock = threading.Lock()
        self._init_csv()

    def _init_csv(self):
        header = ["ts", "acc_x", "acc_y", "acc_z", "pitch", "roll",
                  "posture", "resp_val", "breaths_per_min"]
        with self.csv_lock:
            try:
                with open(CSV_LOGFILE, "x", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
            except FileExistsError:
                pass

    def start(self):
        self.running = True
        self.imu_thread = threading.Thread(target=self._imu_loop, daemon=True)
        self.resp_thread = threading.Thread(target=self._resp_loop, daemon=True)
        self.proc_thread = threading.Thread(target=self._proc_loop, daemon=True)
        self.imu_thread.start()
        self.resp_thread.start()
        self.proc_thread.start()

    def stop(self):
        self.running = False

    def _imu_loop(self):
        period = 1.0 / self.sample_hz
        while self.running:
            try:
                data = self.imu.read_accel_gyro()
            except AttributeError:
                data = self.imu.read_imu()  # simulated
            self.imu_window.append(data)
            time.sleep(period)

    def _resp_loop(self):
        period = 1.0 / self.resp_hz
        while self.running:
            try:
                data = self.resp.read()
            except AttributeError:
                data = self.resp.read_resp()
            self.resp_buffer.append(data)
            time.sleep(period)

    def _estimate_resp_rate(self):
        if len(self.resp_buffer) < 5:
            return None
        times = np.array([d["ts"] for d in self.resp_buffer])
        vals = np.array([d["val"] for d in self.resp_buffer])
        # normalize & filter
        vals = (vals - np.mean(vals)) / (np.std(vals) + 1e-9)
        vals_filt = lowpass_filter(vals, fs=self.resp_hz, cutoff=2.0)
        # peak detection
        peaks, props = find_peaks(vals_filt, prominence=RESP_PEAK_PROMINENCE)
        if len(peaks) < 2:
            return None
        peak_times = times[peaks]
        intervals = np.diff(peak_times)
        # ignore too small intervals
        intervals = intervals[intervals > RESP_MIN_BREATH_INTERVAL]
        if len(intervals) == 0:
            return None
        avg_interval = np.mean(intervals)
        bpm = 60.0 / avg_interval
        return float(bpm)

    def _compute_posture(self):
        if len(self.imu_window) < 5:
            return None, None, None
        acc_x = np.array([d["acc"][0] for d in self.imu_window])
        acc_y = np.array([d["acc"][1] for d in self.imu_window])
        acc_z = np.array([d["acc"][2] for d in self.imu_window])
        # lowpass to remove transient jerks
        ax = np.mean(acc_x)
        ay = np.mean(acc_y)
        az = np.mean(acc_z)
        pitch, roll = compute_pitch_roll_from_acc(ax, ay, az)
        # simple rule-based classification
        posture = "unknown"
        if PITCH_UPRIGHT_MIN <= pitch <= PITCH_UPRIGHT_MAX:
            posture = "upright"
        elif PITCH_SLOUCHED_MIN <= abs(pitch) <= PITCH_SLOUCHED_MAX:
            posture = "slouched"
        elif abs(pitch) >= PITCH_LYING_MIN:
            posture = "lying"
        else:
            posture = "other"
        return pitch, roll, posture

    def _proc_loop(self):
        while self.running:
            ts = now_ts()
            # compute posture from IMU window
            pitch, roll, posture = self._compute_posture()
            # respiratory rate
            breaths_per_min = self._estimate_resp_rate()
            # current raw resp value (most recent)
            resp_val = None
            if len(self.resp_buffer) > 0:
                resp_val = self.resp_buffer[-1]["val"]
            # publish/log
            payload = {
                "ts": ts,
                "pitch": pitch,
                "roll": roll,
                "posture": posture,
                "resp_val": float(resp_val) if resp_val is not None else None,
                "breaths_per_min": breaths_per_min
            }
            self._log_csv(payload)
            if self.use_mqtt and self.mqtt:
                try:
                    self.mqtt.publish(MQTT_TOPIC, str(payload))
                except Exception as e:
                    print("MQTT publish err:", e)
            # print summary to console (concise)
            print(f"{ts} | posture={posture} pitch={pitch:.1f} roll={roll:.1f} Rrate={breaths_per_min if breaths_per_min else 'N/A'}")
            time.sleep(1.0)  # main processing cadence

    def _log_csv(self, payload):
        row = [
            payload["ts"],
            round(payload.get("ax", 0), 4),  # placeholder if needed
            round(payload.get("ay", 0), 4),
            round(payload.get("az", 0), 4),
            f"{payload['pitch']:.3f}" if payload['pitch'] is not None else "",
            f"{payload['roll']:.3f}" if payload['roll'] is not None else "",
            payload["posture"],
            f"{payload['resp_val']:.4f}" if payload["resp_val"] is not None else "",
            f"{payload['breaths_per_min']:.2f}" if payload["breaths_per_min"] is not None else ""
        ]
        with self.csv_lock:
            with open(CSV_LOGFILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(row)

# -------------------- Main CLI --------------------
def main():
    parser = argparse.ArgumentParser(description="Respiratory & Posture Monitor")
    parser.add_argument("--simulate", action="store_true", help="Force simulation mode (no hardware)")
    parser.add_argument("--mqtt", action="store_true", help="Enable MQTT streaming")
    parser.add_argument("--sample-hz", type=int, default=SAMPLE_HZ)
    args = parser.parse_args()

    simulate = args.simulate or not (ADS_LIB_AVAILABLE and True)
    # create sensor sources
    if simulate:
        print("SIMULATION MODE: Using synthetic sensors")
        imu_src = SimulatedSensors(imu_hz=args.sample_hz, resp_hz=RESP_SAMPLE_HZ)
        resp_src = imu_src  # simulated object provides both
    else:
        print("HARDWARE MODE: Initializing MPU6050 + ADS1115")
        try:
            imu_src = MPU6050Driver()
            # ADS init
            i2c = busio.I2C(board.SCL, board.SDA)
            resp_src = ADS1115Driver(i2c=i2c)
        except Exception as e:
            print("Hardware init failed, falling back to simulation:", e)
            simulate = True
            imu_src = SimulatedSensors(imu_hz=args.sample_hz, resp_hz=RESP_SAMPLE_HZ)
            resp_src = imu_src

    # MQTT client
    mqtt_client = None
    if args.mqtt:
        if MQTT_AVAILABLE:
            mqtt_client = mqtt.Client()
            try:
                mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
                mqtt_client.loop_start()
            except Exception as e:
                print("MQTT connect failed:", e)
                mqtt_client = None
        else:
            print("paho-mqtt not installed; skipping MQTT")

    proc = RealTimeProcessor(imu_src, resp_src, sample_hz=args.sample_hz,
                             resp_hz=RESP_SAMPLE_HZ, use_mqtt=(mqtt_client is not None), mqtt_client=mqtt_client)
    print("Starting processor...")
    proc.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopping...")
        proc.stop()
        time.sleep(0.5)
        if mqtt_client:
            mqtt_client.loop_stop()

if __name__ == "__main__":
    main()
