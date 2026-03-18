import pandas as pd
import numpy as np

# ── Simulation parameters ─────────────────────────────────────────────────────
SIM_START_HOUR = 7   # Simulation starts at 07:00 day 1
SIM_N_STEPS    = 30  # 30 hourly time steps: 07:00 day 1 → 13:00 day 2
#
# Time step index mapping:
#   t =  0  →  07:00 day 1
#   t =  1  →  08:00 day 1
#   ...
#   t = 16  →  23:00 day 1
#   t = 17  →  00:00 day 2
#   ...
#   t = 29  →  12:00 day 2   (last chargeable hour)
#   t = 30  →  13:00 day 2   (end of horizon / deadline)


def clock_to_t(hour: int, day: int) -> int:
    """
    Converts a real-clock hour + day to a simulation time step index.
    day 1: hours 7..23  →  t = 0..16
    day 2: hours 0..13  →  t = 17..30
    """
    if day == 1:
        t = hour - SIM_START_HOUR
    else:  # day 2
        t = (24 - SIM_START_HOUR) + hour  # 0 → 17, 13 → 30
    if not (0 <= t <= SIM_N_STEPS):
        raise ValueError(f"Hour {hour:02d}:00 day {day} is outside the simulation window.")
    return t


class ElectricVehicle:
    """
    Represents a single electric vehicle in the condominium.

    Time horizon: 30 hourly steps from 07:00 day 1 to 13:00 day 2.

    SOC values are stored internally as fractions (0.0 to 1.0)
    but read from Excel as integers (0 to 100).

    Attributes
    ----------
    soc_0        : SOC at t=0 (07:00 day 1)
    soc_1        : SOC at the moment the car returns from trip 1
    soc_2        : SOC at the moment the car returns from trip 2 (None if no trip 2)
    ready_by_hour: clock hour on day 2 by which the car must be at 100% SOC
    ready_by_t   : corresponding time step index
    availability : 30-element binary vector (1 = at home and can charge, 0 = away)
    """

    def __init__(self, car_id, model, battery_capacity_kwh, ready_by_hour,
                 departure_1, return_1, soc_0, soc_1,
                 departure_2=None, return_2=None, soc_2=None):

        self.car_id               = int(car_id)
        self.model                = model
        self.battery_capacity_kwh = float(battery_capacity_kwh)

        # ready_by_hour is on day 2 → convert to time step
        self.ready_by_hour = int(ready_by_hour)
        self.ready_by_t    = clock_to_t(self.ready_by_hour, day=2)

        # Store return hours explicitly (used by simulation for SOC resets)
        self.return_1_hour = int(return_1)
        has_trip_2 = (
            departure_2 is not None and return_2 is not None
            and not (pd.isna(departure_2) or pd.isna(return_2))
        )
        self.return_2_hour = int(return_2) if has_trip_2 else None

        # SOC values: read as % integers, stored as fractions
        self.soc_0 = float(soc_0) / 100.0  # at 07:00 day 1
        self.soc_1 = float(soc_1) / 100.0  # on return from trip 1
        self.soc_2 = float(soc_2) / 100.0 if (has_trip_2 and soc_2 is not None) else None

        # Build 30-element availability vector
        self.availability = self._build_availability(
            departure_1, return_1,
            departure_2 if has_trip_2 else None,
            return_2    if has_trip_2 else None,
        )

        # Store departure/return hours (for reference and simulation resets)
        self.departure_1_hour = int(departure_1)
        self.departure_2_hour = int(departure_2) if has_trip_2 else None

    def _build_availability(self, dep1, ret1, dep2=None, ret2=None):
        """
        Builds a 30-element binary availability vector.
        Trips are assumed to occur on day 1.
        1 = at home (can charge), 0 = away.
        """
        avail = np.ones(SIM_N_STEPS, dtype=int)

        # Trip 1 (day 1)
        t_dep1 = clock_to_t(int(dep1), day=1)
        t_ret1 = clock_to_t(int(ret1), day=1)
        avail[t_dep1:t_ret1] = 0

        # Trip 2 (day 1), if present
        if dep2 is not None and ret2 is not None:
            t_dep2 = clock_to_t(int(dep2), day=1)
            t_ret2 = clock_to_t(int(ret2), day=1)
            avail[t_dep2:t_ret2] = 0

        return avail

    def __repr__(self):
        soc2_str = f"{self.soc_2 * 100:.0f}%" if self.soc_2 is not None else "N/A"
        return (
            f"ElectricVehicle(id={self.car_id}, model='{self.model}', "
            f"battery={self.battery_capacity_kwh} kWh, "
            f"ready_by={self.ready_by_hour}:00 day2 (t={self.ready_by_t}), "
            f"SOC0={self.soc_0*100:.0f}%, "
            f"SOC1={self.soc_1*100:.0f}%, "
            f"SOC2={soc2_str}, "
            f"availability={self.availability.tolist()})"
        )


def load_vehicles_from_excel(filepath: str) -> list[ElectricVehicle]:
    """
    Reads the Excel file and returns a list of ElectricVehicle objects,
    one per row in the 'Cars' sheet.
    """
    df = pd.read_excel(filepath, sheet_name="Cars")

    required_cols = {"car_id", "model", "battery_capacity_kwh",
                     "ready_by_hour", "departure_1", "return_1",
                     "soc_0", "soc_1"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in Excel file: {missing}")

    df = df[pd.to_numeric(df["car_id"], errors="coerce").notna()].copy()

    vehicles = []
    for _, row in df.iterrows():
        vehicle = ElectricVehicle(
            car_id               = row["car_id"],
            model                = row["model"],
            battery_capacity_kwh = row["battery_capacity_kwh"],
            ready_by_hour        = row["ready_by_hour"],
            departure_1          = row["departure_1"],
            return_1             = row["return_1"],
            soc_0                = row["soc_0"],
            soc_1                = row["soc_1"],
            departure_2          = row.get("departure_2"),
            return_2             = row.get("return_2"),
            soc_2                = row.get("soc_2"),
        )
        vehicles.append(vehicle)

    return vehicles


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    vehicles = load_vehicles_from_excel("cars_data.xlsx")
    print(f"Loaded {len(vehicles)} vehicles:\n")
    for v in vehicles:
        print(v)
        print(f"  Steps available for charging: {v.availability.sum()}/{SIM_N_STEPS}\n")
