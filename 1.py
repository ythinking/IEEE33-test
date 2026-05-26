import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import opendssdirect as dss
DSS_MODEL_PATH = Path(__file__).with_name("IEEE33_Modified_24h.dss")

def _load_dss(dss_path: Path):
    dss.Basic.ClearAll()
    # No spaces in the default path, but quoting doesn't hurt.
    dss.Text.Command(f'Compile "{str(dss_path)}"')
    dss.Text.Command("Set Mode=Daily")
    dss.Text.Command("Set StepSize=1h")
    dss.Text.Command("Set Number=1")


def _collect_static_topology():
    """
    After compile, read constant metadata (bus indices for each line; bus indices for each load).
    We later read only powers each time step.
    """
    # Lines: store (name, bus1, bus2)
    lines = []
    for lname in dss.Lines.AllNames():
        dss.Lines.Name(lname)
        bus1 = int(dss.Lines.Bus1())
        bus2 = int(dss.Lines.Bus2())
        lines.append((lname, bus1, bus2))

    # Loads: categorize by prefixes
    # Demand loads: LD_{bus}  (positive kW)
    # DER loads: PV_{bus}, WT_{bus}, DG_{bus}, ESS_{bus} (injection modeled as negative kW when discharging)
    demand_loads = []
    der_loads = []
    load_bus = {}
    load_type = {}

    for load_name in dss.Loads.AllNames():
        dss.Loads.Name(load_name)
        bus_names = dss.CktElement.BusNames()
        if not bus_names:
            continue
        bus = int(str(bus_names[0]))
        lname = load_name.lower()
        load_bus[load_name] = bus

        if lname.startswith("ld_"):
            demand_loads.append(load_name)
            load_type[load_name] = "demand"
        elif lname.startswith("pv_"):
            der_loads.append(load_name)
            load_type[load_name] = "pv"
        elif lname.startswith("wt_"):
            der_loads.append(load_name)
            load_type[load_name] = "wt"
        elif lname.startswith("dg_"):
            der_loads.append(load_name)
            load_type[load_name] = "dg"
        elif lname.startswith("ess_"):
            der_loads.append(load_name)
            load_type[load_name] = "ess"
        else:
            # Unknown load; ignore for carbon accounting.
            pass

    # Vsource (assume the grid source is the first one)
    vsource_names = dss.Vsources.AllNames()
    if not vsource_names:
        raise RuntimeError("No Vsource found in the compiled model.")
    vsource_name = vsource_names[0]

    return lines, demand_loads, der_loads, load_bus, load_type, vsource_name


def _get_line_flows(lines):
    """
    For each line, read terminal powers and return outgoing power contributions.
    Returns:
      edge_out: dict[(i,j)] = P_out_from_i_to_j_kW   (only non-negative outflows)
      out_sum: np.array shape (N,) = sum outgoing for each bus i
      in_sum: np.array shape (N,) = sum incoming for each bus i
    """
    n_bus = 33
    edge_out = {}
    out_sum = np.zeros(n_bus)
    in_sum = np.zeros(n_bus)

    for lname, bus1, bus2 in lines:
        dss.Lines.Name(lname)
        tp = dss.CktElement.TotalPowers()
        if len(tp) < 4:
            continue
        P1 = float(tp[0])
        P2 = float(tp[2])

        if P1 > 0:
            i, j = bus1, bus2
            edge_out[(i, j)] = edge_out.get((i, j), 0.0) + P1
            out_sum[i - 1] += P1
        elif P1 < 0:
            in_sum[bus1 - 1] += -P1

        if P2 > 0:
            i, j = bus2, bus1
            edge_out[(i, j)] = edge_out.get((i, j), 0.0) + P2
            out_sum[i - 1] += P2
        elif P2 < 0:
            in_sum[bus2 - 1] += -P2

    return edge_out, out_sum, in_sum


def _build_T_from_flows(edge_out, out_sum):
    n = 33
    T = np.zeros((n, n), dtype=float)
    for (i, j), p_out in edge_out.items():
        denom = out_sum[i - 1]
        if denom > 1e-9:
            T[i - 1, j - 1] = p_out / denom
    return T


def _read_load_powers(load_names):
    """
    Read each load's P (kW) via active CktElement.TotalPowers()[0].
    Returns dict[name] = P_kW
    """
    out = {}
    for name in load_names:
        dss.Loads.Name(name)
        tp = dss.CktElement.TotalPowers()
        if len(tp) < 2:
            out[name] = 0.0
        else:
            out[name] = float(tp[0])
    return out


# Carbon factors (kgCO2/kWh)
EF_GRID = 0.70
EF_DG = 0.50
EF_PV = 0.00
EF_WT = 0.00
EF_ESS = 0.70
EF_BY_TYPE = {"grid": EF_GRID, "dg": EF_DG, "pv": EF_PV, "wt": EF_WT, "ess": EF_ESS}

# 节点碳排放因子计算阈值（kW）
MIN_POWER_KW = 10.0
# 物理上界：略高于主网因子，防止数值异常
EF_MAX_KG = max(EF_GRID, EF_DG, EF_ESS) * 1.05


def _node_ef_kg(A, S, out_sum, in_sum, P_demand, n_bus):
    """
    节点碳排放因子 (kgCO2/kWh)：解 (I - T) @ rho = s，s_i 为节点注入碳强度。
    """
    s = np.zeros(n_bus, dtype=float)
    for i in range(n_bus):
        p_ref = out_sum[i] if out_sum[i] >= MIN_POWER_KW else in_sum[i]
        if p_ref >= MIN_POWER_KW and S[i] > 1e-9:
            s[i] = S[i] / p_ref

    rho = np.linalg.lstsq(A, s, rcond=1e-6)[0]
    EF_node = np.clip(rho, 0.0, EF_MAX_KG)

    # 无网络强度的纯负荷末端，用上游传播结果；仍为 0 则保持 0
    for i in range(n_bus):
        if EF_node[i] < 1e-9 and P_demand[i] >= MIN_POWER_KW:
            p_den = max(in_sum[i], P_demand[i])
            if p_den >= MIN_POWER_KW:
                # 已由 rho 覆盖；若仍为 0 说明拓扑未连通，保持 0
                pass
    return EF_node


def compute_node_carbon(dss_path=None, hours=24):
    """
    Run OpenDSS simulation and return long-format carbon timeseries.

    Columns: hour, bus, P_demand_kW, C_kgCO2_per_h, EF_node_kgCO2_per_kWh, ...
    """
    dss_path = Path(dss_path) if dss_path else DSS_MODEL_PATH
    if not dss_path.exists():
        raise FileNotFoundError(dss_path)

    _load_dss(dss_path)
    lines, demand_loads, der_loads, load_bus, load_type, vsource_name = _collect_static_topology()

    n_bus = 33
    rows = []

    for hr in range(hours):
        dss.Text.Command(f"Set Hour={hr}")
        dss.Solution.Solve()

        edge_out, out_sum, in_sum = _get_line_flows(lines)
        T = _build_T_from_flows(edge_out, out_sum)
        A = np.eye(n_bus) - T

        S = np.zeros(n_bus, dtype=float)
        injection = np.zeros(n_bus, dtype=float)

        der_p = _read_load_powers(der_loads)
        for lname, P_kW in der_p.items():
            bus = load_bus[lname]
            p_inj = max(-P_kW, 0.0)
            if p_inj <= 0:
                continue
            ltype = load_type[lname]
            S[bus - 1] += p_inj * EF_BY_TYPE[ltype]
            injection[bus - 1] += p_inj

        dss.Vsources.Name(vsource_name)
        tp_v = dss.CktElement.TotalPowers()
        P_grid_inj = max(-float(tp_v[0]), 0.0) if len(tp_v) >= 1 else 0.0
        S[0] += P_grid_inj * EF_BY_TYPE["grid"]
        injection[0] += P_grid_inj

        C = np.linalg.lstsq(A, S, rcond=1e-6)[0]

        P_demand = np.zeros(n_bus, dtype=float)
        demand_p = _read_load_powers(demand_loads)
        for lname, P_kW in demand_p.items():
            bus = load_bus[lname]
            P_demand[bus - 1] += max(P_kW, 0.0)

        EF_node = _node_ef_kg(A, S, out_sum, in_sum, P_demand, n_bus)

        for bus in range(1, n_bus + 1):
            rows.append(
                {
                    "hour": hr,
                    "bus": bus,
                    "P_demand_kW": P_demand[bus - 1],
                    "C_kgCO2_per_h": C[bus - 1],
                    "EF_node_kgCO2_per_kWh": EF_node[bus - 1],
                    "P_source_inj_kW": injection[bus - 1],
                    "Tdiag_norm": float(np.mean(np.diag(T))) if hr == 0 else np.nan,
                }
            )

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dss",
        default=str(Path(__file__).with_name("IEEE33_Modified_24h.dss")),
        help="Path to the OpenDSS .dss model file.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).with_name("node_carbon_timeseries.csv")),
        help="Output CSV path.",
    )
    parser.add_argument("--hours", type=int, default=24, help="Number of hours to simulate (starting at 0).")
    args = parser.parse_args()

    dss_path = Path(args.dss)
    out_csv = Path(args.out)
    if not dss_path.exists():
        raise FileNotFoundError(dss_path)

    df = compute_node_carbon(dss_path, args.hours)
    for hr in range(args.hours):
        sub = df[df["hour"] == hr]
        if not sub.empty:
            mx = sub["EF_node_kgCO2_per_kWh"].max()
            print(f"[hour {hr:02d}] solved; max EF_node={mx:.4f} kgCO2/kWh")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()

