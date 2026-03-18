from gurobipy import *
import pandas as pd
from time import time
from cars import load_vehicles_from_excel, SIM_START_HOUR, SIM_N_STEPS, clock_to_t

###############################################################################
# Physical parameters
###############################################################################
LINE_LIMIT  = 1000   # [kW]  max power from the grid to the condominium
P_MAX       = 11.0    # [kW]  max wallbox charging power per car
DELTA_T     = 1.0     # [h]   time step duration

###############################################################################
# Data loading
###############################################################################
def load_prices(filepath: str) -> dict:
    """
    Reads the energy price CSV and returns a dict {t: price_eur_kwh}.
    """
    df = pd.read_csv(filepath, sep=';')
    return dict(zip(df['t'].astype(int), df['price_eur_kwh'].astype(float)))


def check_model_status(model):
    """Checks Gurobi status and prints IIS constraints if infeasible."""
    status = model.status
    if status != GRB.Status.OPTIMAL:
        if status == GRB.Status.UNBOUNDED:
            print('The model is unbounded.')
        elif status == GRB.Status.INFEASIBLE:
            print('The model is infeasible. Computing IIS...')
            model.computeIIS()
            print('The following constraint(s) cannot be satisfied:')
            for c in model.getConstrs():
                if c.IISConstr:
                    print(' ', c.constrName)
        else:
            print(f'Optimization stopped with status {status}.')
        exit(0)


def print_solution(model, P, SOC, vehicles, prices, T):
    """Prints a summary of the optimal charging schedule."""
    print('\n' + '='*70)
    print(f'  OPTIMAL SOLUTION  |  Total cost: {model.ObjVal:.4f} €')
    print('='*70)

    for car in vehicles:
        i = car.car_id
        print(f'\n  Car {i:>2} – {car.model}  '
              f'(Cap={car.battery_capacity_kwh} kWh, '
              f'deadline t={car.ready_by_t})')
        print(f'  {"t":>4}  {"clock":>10}  {"P[kW]":>8}  {"SOC[%]":>8}  {"price€/kWh":>12}')
        for t in T:
            day    = 1 if t <= 16 else 2
            hr     = (SIM_START_HOUR + t) % 24
            clock  = f'day{day} {hr:02d}:00'
            p_val  = P[i, t].X
            s_val  = SOC[i, t].X * 100
            c_val  = prices[t]
            marker = ' ◄ charging' if p_val > 1e-4 else ''
            print(f'  {t:>4}  {clock:>10}  {p_val:>8.2f}  {s_val:>7.1f}%  {c_val:>12.6f}{marker}')

    print('\n  Total power flow per time step:')
    print(f'  {"t":>4}  {"clock":>10}  {"total P[kW]":>12}  {"price€/kWh":>12}')
    for t in T:
        day   = 1 if t <= 16 else 2
        hr    = (SIM_START_HOUR + t) % 24
        clock = f'day{day} {hr:02d}:00'
        total = sum(P[car.car_id, t].X for car in vehicles)
        print(f'  {t:>4}  {clock:>10}  {total:>12.2f}  {prices[t]:>12.6f}')
    print('='*70 + '\n')


###############################################################################
# Optimization model
###############################################################################
def run_simulation(vehicles, prices):
    """
    Builds and solves the MILP for smart EV charging in a condominium.

    Decision variables:
      P[i,t]   – charging power of car i at time step t  [kW]  (continuous)
      SOC[i,t] – state of charge of car i at time step t        (continuous, 0–1)

    Objective: minimize total energy cost over the horizon
      min  Σ_{i,t}  P[i,t] * c[t] * DELTA_T

    Constraints:
      1. SOC initial condition       SOC[i,0] = soc_0[i]
      2. SOC dynamics                SOC[i,t] = SOC[i,t-1] + P[i,t]*DELTA_T / Cap[i]
      3. SOC reset at return trip 1  SOC[i, t_ret1] = soc_1[i] + P[i,t_ret1]*DELTA_T / Cap[i]
      4. SOC reset at return trip 2  SOC[i, t_ret2] = soc_2[i] + P[i,t_ret2]*DELTA_T / Cap[i]
      5. SOC deadline                SOC[i, ready_by_t] = 1.0
      6. SOC bounds                  0 <= SOC[i,t] <= 1
      7. No charging while away      P[i,t] <= P_MAX * avail[i,t]
      8. Power non-negative          P[i,t] >= 0
      9. Grid line limit             Σ_i P[i,t] <= LINE_LIMIT  for all t
    """

    T = range(SIM_N_STEPS)   # t = 0, 1, ..., 29
    I = [car.car_id for car in vehicles]
    car_map = {car.car_id: car for car in vehicles}

    model = Model("A2A_GreenCharge_Scenario1")

    # ── Decision variables ────────────────────────────────────────────────────
    P   = {}
    SOC = {}
    for car in vehicles:
        i = car.car_id
        for t in T:
            P[i, t]   = model.addVar(lb=0.0, ub=P_MAX,
                                     vtype=GRB.CONTINUOUS,
                                     name=f'P[{i},{t}]')
            SOC[i, t] = model.addVar(lb=0.0, ub=1.0,
                                     vtype=GRB.CONTINUOUS,
                                     name=f'SOC[{i},{t}]')
    model.update()

    # ── Objective function ────────────────────────────────────────────────────
    model.setObjective(
        quicksum(P[i, t] * prices[t] * DELTA_T
                 for i in I for t in T),
        GRB.MINIMIZE
    )
    model.update()

    # ── Constraints ───────────────────────────────────────────────────────────
    for car in vehicles:
        i    = car.car_id
        cap  = car.battery_capacity_kwh

        # Identify reset time steps for this car
        t_ret1 = clock_to_t(int(car.return_1_hour), day=1)
        t_ret2 = clock_to_t(int(car.return_2_hour), day=1) if car.soc_2 is not None else None

        for t in T:

            # 1 & 3 & 4 – SOC dynamics (with resets where needed)
            if t == 0:
                # Initial condition
                model.addConstr(
                    SOC[i, t] == car.soc_0 + P[i, t] * DELTA_T / cap,
                    name=f'SOC_init[{i}]'
                )
            elif t == t_ret1:
                # Reset: car returns from trip 1 with soc_1
                model.addConstr(
                    SOC[i, t] == car.soc_1 + P[i, t] * DELTA_T / cap,
                    name=f'SOC_reset1[{i}]'
                )
            elif t_ret2 is not None and t == t_ret2:
                # Reset: car returns from trip 2 with soc_2
                model.addConstr(
                    SOC[i, t] == car.soc_2 + P[i, t] * DELTA_T / cap,
                    name=f'SOC_reset2[{i}]'
                )
            else:
                # Normal SOC dynamics
                model.addConstr(
                    SOC[i, t] == SOC[i, t-1] + P[i, t] * DELTA_T / cap,
                    name=f'SOC_dyn[{i},{t}]'
                )

            # 7 – No charging while away
            model.addConstr(
                P[i, t] <= P_MAX * int(car.availability[t]),
                name=f'avail[{i},{t}]'
            )

        # 5 – SOC deadline: car must be full by ready_by_t
        model.addConstr(
            SOC[i, car.ready_by_t] == 1.0,
            name=f'deadline[{i}]'
        )

    # 9 – Grid line limit
    for t in T:
        model.addConstr(
            quicksum(P[i, t] for i in I) <= LINE_LIMIT,
            name=f'line_limit[{t}]'
        )

    # ── Solve ─────────────────────────────────────────────────────────────────
    model.setParam('LogFile', 'gurobi_log.txt')
    model.update()
    model.write('simulation.lp')   # useful for debugging
    model.optimize()

    check_model_status(model)
    print_solution(model, P, SOC, vehicles, prices, T)

    return model, P, SOC


###############################################################################
# Entry point
###############################################################################
if __name__ == '__main__':
    vehicles = load_vehicles_from_excel('data/cars_data.xlsx')
    prices   = load_prices('data/el_price_horly.csv')

    # Expose return hours on the car object (needed for reset constraints)
    # These are read from Excel via cars.py; we store them at load time
    print(f'Loaded {len(vehicles)} vehicles and {len(prices)} price time steps.\n')

    start = time()
    run_simulation(vehicles, prices)
    print(f'Run time: {time() - start:.2f} s')
