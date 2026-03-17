import pandas as pd
import numpy as np


class ElectricVehicle:
    """
    Represents a single electric vehicle in the condominium.
    """

    def __init__(self, car_id, model, battery_capacity_kwh, ready_by_hour,
                 departure_1, return_1, soc0, soc1, soc2=None, departure_2=None, return_2=None):
        self.car_id = int(car_id)
        self.model = model
        self.battery_capacity_kwh = float(battery_capacity_kwh)
        self.ready_by_hour = int(ready_by_hour)
        
        # SOC properties converted from percentage to decimal
        self.soc0 = float(soc0)
        self.soc1 = float(soc1)
        
        # Gestione SOC2 opzionale
        if soc2 is not None and not pd.isna(soc2):
            self.soc2 = float(soc2)
        else:
            self.soc2 = None

        # Build the 24-element availability vector
        self.availability = self._build_availability(
            departure_1, return_1, departure_2, return_2
        )

    def _build_availability(self, dep1, ret1, dep2=None, ret2=None):
        avail = np.ones(24, dtype=int)
        avail = self._apply_trip(avail, int(dep1), int(ret1))

        if dep2 is not None and ret2 is not None and not (
            pd.isna(dep2) or pd.isna(ret2)
        ):
            avail = self._apply_trip(avail, int(dep2), int(ret2))

        return avail

    def _apply_trip(self, avail, departure, return_hour):
        if departure < return_hour:
            avail[departure:return_hour] = 0
        else:
            avail[departure:] = 0
            avail[:return_hour] = 0
        return avail

    def __repr__(self):
        soc2_str = f"{self.soc2:.2f}" if self.soc2 is not None else "N/A"
        return (
            f"ElectricVehicle(id={self.car_id}, model='{self.model}', "
            f"battery={self.battery_capacity_kwh} kWh, "
            f"SOC0={self.soc0:.2f}, SOC1={self.soc1:.2f}, SOC2={soc2_str}, "
            f"ready_by={self.ready_by_hour}:00, "
            f"availability={self.availability.tolist()})"
        )


def load_vehicles_from_excel(filepath: str) -> list[ElectricVehicle]:
    df = pd.read_excel(filepath, sheet_name="Cars")

    # SOC2 rimosso dai required_cols perché opzionale
    required_cols = {"car_id", "model", "battery_capacity_kwh",
                     "ready_by_hour", "departure_1", "return_1",
                     "SOC0", "SOC1"}
    
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in Excel file: {missing}")

    df = df[pd.to_numeric(df["car_id"], errors="coerce").notna()].copy()

    vehicles = []
    for _, row in df.iterrows():
        vehicle = ElectricVehicle(
            car_id=row["car_id"],
            model=row["model"],
            battery_capacity_kwh=row["battery_capacity_kwh"],
            ready_by_hour=row["ready_by_hour"],
            departure_1=row["departure_1"],
            return_1=row["return_1"],
            soc0=row["SOC0"],
            soc1=row["SOC1"],
            soc2=row.get("SOC2"), # Usa .get() per gestire l'assenza della colonna
            departure_2=row.get("departure_2"),
            return_2=row.get("return_2"),
        )
        vehicles.append(vehicle)

    return vehicles


if __name__ == "__main__":
    vehicles = load_vehicles_from_excel("data/cars_data.xlsx")
    print(f"Loaded {len(vehicles)} vehicles:\n")
    for v in vehicles:
        print(v)
        print(f"   Hours available for charging: {v.availability.sum()}/24\n")