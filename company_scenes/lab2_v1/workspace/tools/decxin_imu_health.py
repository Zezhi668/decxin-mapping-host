"""Physical checks for Decxin IMU data before calibration capture and fitting."""
from collections import deque
import math
from statistics import median


# A device returning twelve 0xff data bytes decodes to -1 on all six axes.
# Allow float32 conversion rounding without treating individual zero axes as bad.
RAW_MINUS_ONE = (-math.radians(0.035),) * 3 + (-0.122 * 0.001 * 9.80665,) * 3
RECOVERY = 'Hold the rig still; reconnect the camera USB cable if this persists.'


def imu_values(message):
    """Return gyro xyz in rad/s followed by acceleration xyz in m/s²."""
    gyro, accel = message.angular_velocity, message.linear_acceleration
    return (gyro.x, gyro.y, gyro.z, accel.x, accel.y, accel.z)


def invalid_imu_reason(values):
    """Reject non-finite data and the specific all-six-axes 0xff signature."""
    if len(values) != 6 or not all(math.isfinite(value) for value in values):
        return 'non-finite or incomplete IMU measurements'
    if all(math.isclose(value, expected, rel_tol=1e-5, abs_tol=1e-9)
           for value, expected in zip(values, RAW_MINUS_ONE)):
        return 'all six IMU axes contain the invalid 0xff / raw -1 signature'
    return None


class ImuHealth:
    """Use arrival times, independently of device time, to supervise live data."""
    def __init__(self, window_s=0.6, minimum_span_s=0.5):
        self.window_s = window_s
        self.minimum_span_s = minimum_span_s
        self.samples = deque(maxlen=2000)
        self.last_seen = None
        self.invalid_since = None
        self.invalid_reason = None

    def add(self, values, now):
        values = tuple(values)
        reason = invalid_imu_reason(values)
        self.last_seen = now
        self.samples.append((now, values, reason))
        if reason:
            if self.invalid_since is None:
                self.invalid_since = now
            self.invalid_reason = reason
        else:
            self.invalid_since = self.invalid_reason = None
        self._prune(now)

    def _prune(self, now):
        while self.samples and now - self.samples[0][0] > self.window_s:
            self.samples.popleft()

    def recording_failure(self, now):
        """Motion may remove gravity briefly; only bad values or lost data stop it."""
        if self.last_seen is None or now - self.last_seen > 1.0:
            return 'no live IMU data for more than 1 second'
        if self.invalid_since is not None and now - self.invalid_since >= 0.5:
            return self.invalid_reason
        return None

    def snapshot(self, now):
        """Require a recent held-still window with gravity before any stage starts."""
        self._prune(now)
        norms = [math.sqrt(sum(value * value for value in values[3:]))
                 for _, values, reason in self.samples if reason is None]
        acceleration = median(norms) if norms else None
        result = {'valid_for_start': False, 'recent_samples': len(self.samples),
                  'median_acceleration_norm_m_s2': acceleration,
                  'recording_failure': self.recording_failure(now)}
        reasons = [reason for _, _, reason in self.samples if reason]
        if self.last_seen is None or now - self.last_seen > 0.5:
            state, message = 'stale', 'IMU INVALID: no recent IMU data. ' + RECOVERY
        elif reasons:
            state, message = 'invalid', 'IMU INVALID: ' + reasons[-1] + '. ' + RECOVERY
        elif acceleration is not None and acceleration < 1.0:
            state, message = 'invalid', 'IMU INVALID: no gravity detected while held still. ' + RECOVERY
        elif (len(self.samples) < 10 or not self.samples
              or self.samples[-1][0] - self.samples[0][0] < self.minimum_span_s - 1e-9):
            state, message = 'waiting', 'Waiting for 0.5 seconds of healthy IMU data; hold the rig still.'
        else:
            state, message = 'ready', 'IMU ready: recent measurements contain gravity.'
            result['valid_for_start'] = True
        result.update(state=state, message=message)
        return result
