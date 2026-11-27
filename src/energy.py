"""Energy of one position report, from public datasheets (typical values, 25 °C).

GNSS: u-blox MAX-M10S data sheet UBX-20035208 R08, Table 15 (3.0 V supply, GPS only):
      acquisition 8 mA at VCC (average from start-up to first fix) + 2.1 mA at V_IO;
      Table 3 (single-GNSS mode, GPS): TTFF hot start 1 s, cold start 29 s.
Radio: Semtech SX1276 data sheet Rev. 7, IDDT at +13 dBm on RFO pin = 29 mA, VDD = 3.3 V.
Accelerometer: ST LIS2DW12 data sheet, low-power mode 1 at 25 Hz = 1.5 µA at 1.8 V.
"""
from . import radio

GNSS_V, GNSS_ACQ_A = 3.0, 8e-3 + 2.1e-3
TTFF_HOT_S, TTFF_COLD_S = 1.0, 29.0
RADIO_V, RADIO_TX_A = 3.3, 29e-3
ACC_V, ACC_A = 1.8, 1.5e-6
FIX_PAYLOAD_BYTES = 11   # assumption: lat, lon, accuracy, status in a compact uplink


def gnss_fix_j(ttff_s=TTFF_HOT_S):
    return GNSS_V * GNSS_ACQ_A * ttff_s


def uplink_j(sf, payload=FIX_PAYLOAD_BYTES):
    return RADIO_V * RADIO_TX_A * radio.airtime_s(payload, sf)


def report_j(sf, ttff_s=TTFF_HOT_S):
    """One position report = one GNSS fix + one LoRaWAN uplink (RX windows ignored)."""
    return gnss_fix_j(ttff_s) + uplink_j(sf)


def accelerometer_j_per_day():
    return ACC_V * ACC_A * 86400
