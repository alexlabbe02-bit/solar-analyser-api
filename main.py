"""
Solar Analyzer v5 — FastAPI Backend
Fábrica Baja California Norte · 2,700 kWp
Deploy en Railway.app
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
import numpy as np
import math

# ══════════════════════════════════════════════════════════════
# APP SETUP
# ══════════════════════════════════════════════════════════════
app = FastAPI(
    title="Solar Analyzer API",
    description="Backend para análisis financiero sistema solar 2,700 kWp · Baja California Norte",
    version="5.0.0",
)

# CORS — permite que Lovable (cualquier origen) llame a la API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # En producción cambiar a tu URL de Lovable
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN DEL SISTEMA (de config.py)
# ══════════════════════════════════════════════════════════════
CONFIG = {
    # Sistema solar
    "NUM_PANELES": 4321,
    "WP_PANEL": 625,
    "KWP_TOTAL": 4321 * 625 / 1000,  # 2700.625 kWp

    # Consumo real mensual (kWh/mes)
    "CONSUMO_MENSUAL": [
        445320, 421870, 468510, 452880, 470220, 502640,
        515300, 498900, 461780, 468550, 421200, 414202
    ],

    # Generación PVWatts (kWh/kWp·mes)
    "GEN_MENSUAL_KWH_KWP": [
        114, 116, 156, 156, 169, 181,
        178, 174, 145, 140, 122, 112
    ],

    # Financieros base
    "TARIFA": 2.50,
    "INC_TARIFA": 0.05,
    "WACC": 0.10,
    "INC_CONSUMO": 0.015,
    "DEGRADACION": 0.005,
    "VIDA_UTIL": 25,
    "COBERTURA_EXISTENTE": 0.32,

    # O&M
    "OM_ANIO1": 2_900_000,
    "INC_OM": 0.03,
    "ANIO_REEMPLAZO_INV": 12,
    "COSTO_REEMPLAZO_INV": 38_000_000,

    # BESS
    "BESS_COSTO_KWH": 8_000,
    "BESS_CAPACIDAD_KWH": 5_000,
    "HORAS_SOL": 11,
    "HORAS_NOCHE": 13,

    # Escenarios EPC
    "ESCENARIOS_EPC": {
        "optimista":   {"inv_kwp": 12000, "tarifa": 3.00, "inc_tar": 0.08, "wacc": 0.08},
        "conservador": {"inv_kwp": 16000, "tarifa": 2.50, "inc_tar": 0.05, "wacc": 0.10},
        "pesimista":   {"inv_kwp": 20000, "tarifa": 2.00, "inc_tar": 0.03, "wacc": 0.12},
    },
    "PRECIO_EXCEDENTE": 1.20,
    "CO2_FACTOR": 0.45,  # ton CO2/MWh
}

# ══════════════════════════════════════════════════════════════
# MODELOS PYDANTIC (esquemas de entrada/salida)
# ══════════════════════════════════════════════════════════════
class ParametrosDCF(BaseModel):
    num_paneles: int = Field(4321, description="Número de paneles instalados")
    wp_panel: float = Field(625, description="Potencia por panel en Wp")
    inversion_total_mxn: float = Field(43_200_000, description="Inversión total en MXN")
    tarifa_kwh: float = Field(2.50, description="Tarifa eléctrica MXN/kWh año 1")
    inc_tarifa: float = Field(0.05, description="Incremento anual tarifa (0.05 = 5%)")
    wacc: float = Field(0.10, description="Tasa de descuento WACC (0.10 = 10%)")
    inc_consumo: float = Field(0.015, description="Incremento anual consumo (0.015 = 1.5%)")
    anos: int = Field(25, description="Horizonte de análisis en años")
    incluir_bess: bool = Field(False, description="¿Incluir batería BESS?")
    capacidad_bess_kwh: Optional[float] = Field(None, description="Capacidad BESS en kWh")

class ParametrosBESS(BaseModel):
    capacidad_kwh: float = Field(5000, description="Capacidad BESS en kWh")
    costo_kwh: float = Field(8000, description="Costo instalado MXN/kWh")
    inversion_solar_base: float = Field(43_200_000, description="Inversión solar sin BESS")
    tarifa_kwh: float = Field(2.50, description="Tarifa CFE MXN/kWh")
    wacc: float = Field(0.10, description="WACC para descuento")

# ══════════════════════════════════════════════════════════════
# FUNCIONES DE CÁLCULO (equivalentes a dcf.py y battery.py)
# ══════════════════════════════════════════════════════════════

def calcular_generacion_anual(num_paneles: int, wp_panel: float, degradacion: float = 0.005) -> float:
    """Generación año 1 en kWh"""
    kwp = num_paneles * wp_panel / 1000
    gen_base = sum(CONFIG["GEN_MENSUAL_KWH_KWP"]) * kwp
    return gen_base

def calcular_tir_newton(flujos: List[float], tol: float = 1e-6, max_iter: int = 1000) -> float:
    """Newton-Raphson para TIR"""
    r = 0.1  # estimado inicial
    for _ in range(max_iter):
        npv = sum(f / (1 + r) ** t for t, f in enumerate(flujos))
        dnpv = sum(-t * f / (1 + r) ** (t + 1) for t, f in enumerate(flujos))
        if abs(dnpv) < 1e-12:
            break
        r_new = r - npv / dnpv
        if abs(r_new - r) < tol:
            return r_new
        r = r_new
    return r

def calcular_dcf(
    num_paneles: int,
    wp_panel: float,
    inversion: float,
    tarifa: float,
    inc_tarifa: float,
    wacc: float,
    inc_consumo: float,
    anos: int,
    capacidad_bess: float = 0,
    costo_bess_kwh: float = 8000,
) -> dict:
    """DCF completo 25 años"""
    kwp = num_paneles * wp_panel / 1000
    consumo_anual = sum(CONFIG["CONSUMO_MENSUAL"])
    gen_base = calcular_generacion_anual(num_paneles, wp_panel)
    cobertura_existente = CONFIG["COBERTURA_EXISTENTE"]
    objetivo_kwh = consumo_anual * (1 - cobertura_existente)

    # Inversión total incluyendo BESS
    inversion_bess = capacidad_bess * costo_bess_kwh if capacidad_bess > 0 else 0
    inversion_total = inversion + inversion_bess

    flujos = [-inversion_total]
    flujos_desc = [-inversion_total]
    flujos_acum = [-inversion_total]
    flujos_desc_acum = [-inversion_total]
    tabla_anual = []

    om = CONFIG["OM_ANIO1"]

    for t in range(1, anos + 1):
        # Generación con degradación
        gen_t = gen_base * (1 - CONFIG["DEGRADACION"]) ** t
        # Consumo con incremento
        consumo_t = consumo_anual * (1 + inc_consumo) ** (t - 1)
        objetivo_t = consumo_t * (1 - cobertura_existente)
        # Tarifa año t
        tarifa_t = tarifa * (1 + inc_tarifa) ** (t - 1)

        # Self-consumption con BESS
        if capacidad_bess > 0:
            factor_sc = 0.967  # 96.7% con BESS
        else:
            factor_sc = 0.596  # 59.6% sin BESS

        gen_aprovechada = min(gen_t * factor_sc, objetivo_t)
        excedente = max(gen_t - objetivo_t, 0)

        # Ingresos
        ahorro = gen_aprovechada * tarifa_t
        venta_exc = excedente * CONFIG["PRECIO_EXCEDENTE"]
        ingresos = ahorro + venta_exc

        # Egresos
        om_t = om * (1 + CONFIG["INC_OM"]) ** (t - 1)
        reemplazo = CONFIG["COSTO_REEMPLAZO_INV"] if t == CONFIG["ANIO_REEMPLAZO_INV"] else 0
        egresos = om_t + reemplazo

        flujo_bruto = ingresos - egresos
        factor_desc = 1 / (1 + wacc) ** t
        flujo_desc = flujo_bruto * factor_desc

        flujos.append(flujo_bruto)
        flujos_desc.append(flujo_desc)
        flujos_acum.append(flujos_acum[-1] + flujo_bruto)
        flujos_desc_acum.append(flujos_desc_acum[-1] + flujo_desc)

        tabla_anual.append({
            "anio": t,
            "año_calendario": 2025 + t,
            "generacion_kwh": round(gen_t),
            "consumo_kwh": round(consumo_t),
            "cobertura_pct": round(gen_aprovechada / objetivo_t * 100, 1),
            "tarifa_mxn": round(tarifa_t, 4),
            "ahorro_mxn": round(ahorro),
            "venta_excedente_mxn": round(venta_exc),
            "om_mxn": round(om_t),
            "reemplazo_mxn": round(reemplazo),
            "flujo_bruto_mxn": round(flujo_bruto),
            "flujo_desc_mxn": round(flujo_desc),
            "flujo_acum_mxn": round(flujos_acum[-1]),
            "flujo_desc_acum_mxn": round(flujos_desc_acum[-1]),
        })

    van = sum(flujos_desc)
    tir = calcular_tir_newton(flujos)
    payback = next((t for t, fa in enumerate(flujos_acum) if fa >= 0), None)
    payback_desc = next((t for t, fa in enumerate(flujos_desc_acum) if fa >= 0), None)
    ahorro_total = sum(f for f in flujos if f > 0)
    co2_evitado = gen_base * 0.001 * CONFIG["CO2_FACTOR"] * anos

    return {
        "van_mxn": round(van),
        "tir_pct": round(tir * 100, 2),
        "payback_anios": payback,
        "payback_desc_anios": payback_desc,
        "inversion_total_mxn": round(inversion_total),
        "inversion_bess_mxn": round(inversion_bess),
        "ahorro_total_25a_mxn": round(ahorro_total),
        "generacion_anio1_kwh": round(gen_base),
        "co2_evitado_25a_ton": round(co2_evitado),
        "kwp_instalados": round(kwp, 1),
        "año_rebase": next(
            (2025 + r["anio"] for r in tabla_anual
             if r["generacion_kwh"] >= r["consumo_kwh"]), None
        ),
        "tabla_anual": tabla_anual,
    }

# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/")
def root():
    """Health check"""
    return {
        "status": "✅ Solar Analyzer API corriendo",
        "version": "5.0.0",
        "proyecto": "Sistema Solar 2,700 kWp · Baja California Norte",
        "endpoints": [
            "POST /calcular-dcf",
            "POST /calcular-bess",
            "GET  /escenarios-epc",
            "GET  /datos-tecnicos",
            "GET  /config",
        ]
    }

# ── ENDPOINT 1: DCF COMPLETO ─────────────────────────────────
@app.post("/calcular-dcf")
def endpoint_calcular_dcf(params: ParametrosDCF):
    """
    Calcula el DCF completo a 25 años.
    Devuelve VAN, TIR, Payback y tabla anual completa.
    """
    try:
        resultado = calcular_dcf(
            num_paneles=params.num_paneles,
            wp_panel=params.wp_panel,
            inversion=params.inversion_total_mxn,
            tarifa=params.tarifa_kwh,
            inc_tarifa=params.inc_tarifa,
            wacc=params.wacc,
            inc_consumo=params.inc_consumo,
            anos=params.anos,
            capacidad_bess=params.capacidad_bess_kwh or 0,
        )
        return {"success": True, "data": resultado}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── ENDPOINT 2: ANÁLISIS BESS ────────────────────────────────
@app.post("/calcular-bess")
def endpoint_calcular_bess(params: ParametrosBESS):
    """
    Compara Caso 1 (sin BESS) vs Caso 2 (con BESS).
    Devuelve self-consumption, VAN de cada caso y diferencia.
    """
    try:
        # Caso 1: sin BESS
        caso1 = calcular_dcf(
            num_paneles=CONFIG["NUM_PANELES"],
            wp_panel=CONFIG["WP_PANEL"],
            inversion=params.inversion_solar_base,
            tarifa=params.tarifa_kwh,
            inc_tarifa=CONFIG["INC_TARIFA"],
            wacc=params.wacc,
            inc_consumo=CONFIG["INC_CONSUMO"],
            anos=25,
            capacidad_bess=0,
        )
        # Caso 2: con BESS
        caso2 = calcular_dcf(
            num_paneles=CONFIG["NUM_PANELES"],
            wp_panel=CONFIG["WP_PANEL"],
            inversion=params.inversion_solar_base,
            tarifa=params.tarifa_kwh,
            inc_tarifa=CONFIG["INC_TARIFA"],
            wacc=params.wacc,
            inc_consumo=CONFIG["INC_CONSUMO"],
            anos=25,
            capacidad_bess=params.capacidad_kwh,
            costo_bess_kwh=params.costo_kwh,
        )
        return {
            "success": True,
            "data": {
                "caso1_sin_bess": {
                    "descripcion": "Solo solar — sin batería",
                    "self_consumption_pct": 59.6,
                    "cfe_nocturno_kwh_año": 1_430_000,
                    "van_mxn": caso1["van_mxn"],
                    "tir_pct": caso1["tir_pct"],
                    "payback_anios": caso1["payback_anios"],
                    "inversion_total_mxn": caso1["inversion_total_mxn"],
                },
                "caso2_con_bess": {
                    "descripcion": f"100% Renovable — BESS {params.capacidad_kwh:,.0f} kWh",
                    "self_consumption_pct": 96.7,
                    "cfe_nocturno_kwh_año": 0,
                    "van_mxn": caso2["van_mxn"],
                    "tir_pct": caso2["tir_pct"],
                    "payback_anios": caso2["payback_anios"],
                    "inversion_total_mxn": caso2["inversion_total_mxn"],
                    "costo_bess_adicional_mxn": round(params.capacidad_kwh * params.costo_kwh),
                },
                "comparacion": {
                    "diferencia_van_mxn": round(caso2["van_mxn"] - caso1["van_mxn"]),
                    "diferencia_tir_pct": round(caso2["tir_pct"] - caso1["tir_pct"], 2),
                    "recomendacion": (
                        "BESS mejora la autonomía energética pero reduce el VAN. "
                        "Recomendado si el objetivo es 100% renovable."
                        if caso2["van_mxn"] < caso1["van_mxn"]
                        else "BESS mejora tanto el VAN como la autonomía."
                    ),
                }
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ── ENDPOINT 3: ESCENARIOS EPC ───────────────────────────────
@app.get("/escenarios-epc")
def endpoint_escenarios_epc():
    """
    Devuelve los 3 escenarios EPC precalculados:
    Optimista, Conservador y Pesimista.
    """
    resultados = {}
    for nombre, esc in CONFIG["ESCENARIOS_EPC"].items():
        kwp = CONFIG["NUM_PANELES"] * CONFIG["WP_PANEL"] / 1000
        inversion = esc["inv_kwp"] * kwp
        r = calcular_dcf(
            num_paneles=CONFIG["NUM_PANELES"],
            wp_panel=CONFIG["WP_PANEL"],
            inversion=inversion,
            tarifa=esc["tarifa"],
            inc_tarifa=esc["inc_tar"],
            wacc=esc["wacc"],
            inc_consumo=CONFIG["INC_CONSUMO"],
            anos=25,
        )
        resultados[nombre] = {
            "inv_kwp_mxn": esc["inv_kwp"],
            "inversion_total_mxn": round(inversion),
            "tarifa_base_mxn": esc["tarifa"],
            "inc_tarifa_pct": esc["inc_tar"] * 100,
            "wacc_pct": esc["wacc"] * 100,
            "van_mxn": r["van_mxn"],
            "tir_pct": r["tir_pct"],
            "payback_anios": r["payback_anios"],
            "viable": r["van_mxn"] > 0,
        }
    return {"success": True, "data": resultados}

# ── ENDPOINT 4: DATOS TÉCNICOS MENSUALES ────────────────────
@app.get("/datos-tecnicos")
def endpoint_datos_tecnicos():
    """
    Devuelve perfil mensual de consumo vs generación,
    cobertura mensual y tabla de proyección 2026-2040.
    """
    kwp = CONFIG["NUM_PANELES"] * CONFIG["WP_PANEL"] / 1000
    meses = ["Enero","Febrero","Marzo","Abril","Mayo","Junio",
             "Julio","Agosto","Septiembre","Octubre","Noviembre","Diciembre"]

    tabla_mensual = []
    for i, mes in enumerate(meses):
        consumo = CONFIG["CONSUMO_MENSUAL"][i]
        gen = CONFIG["GEN_MENSUAL_KWH_KWP"][i] * kwp
        cobertura = gen / consumo
        tabla_mensual.append({
            "mes": mes,
            "consumo_kwh": consumo,
            "gen_kwh_kwp": CONFIG["GEN_MENSUAL_KWH_KWP"][i],
            "generacion_kwh": round(gen),
            "cobertura_pct": round(cobertura * 100, 1),
            "excedente_kwh": round(gen - consumo),
        })

    consumo_anual = sum(CONFIG["CONSUMO_MENSUAL"])
    gen_anual = sum(CONFIG["GEN_MENSUAL_KWH_KWP"]) * kwp

    # Proyección 2026-2040
    proyeccion = []
    for t in range(1, 16):
        año = 2025 + t
        consumo_t = consumo_anual * (1 + CONFIG["INC_CONSUMO"]) ** (t - 1)
        gen_t = gen_anual * (1 - CONFIG["DEGRADACION"]) ** t
        proyeccion.append({
            "año": año,
            "consumo_kwh": round(consumo_t),
            "generacion_kwh": round(gen_t),
            "cobertura_pct": round(gen_t / consumo_t * 100, 1),
            "excedente_kwh": round(gen_t - consumo_t),
            "rebase": gen_t >= consumo_t,
        })

    return {
        "success": True,
        "data": {
            "sistema": {
                "num_paneles": CONFIG["NUM_PANELES"],
                "wp_panel": CONFIG["WP_PANEL"],
                "kwp_total": round(kwp, 1),
                "consumo_anual_kwh": consumo_anual,
                "generacion_anio1_kwh": round(gen_anual),
                "cobertura_anual_pct": round(gen_anual / consumo_anual * 100, 1),
                "co2_evitado_anio1_ton": round(gen_anual * 0.001 * CONFIG["CO2_FACTOR"]),
            },
            "tabla_mensual": tabla_mensual,
            "proyeccion_2026_2040": proyeccion,
            "año_rebase": next(
                (p["año"] for p in proyeccion if p["rebase"] == False), None
            ),
        }
    }

# ── ENDPOINT 5: CONFIG COMPLETA ──────────────────────────────
@app.get("/config")
def endpoint_config():
    """Devuelve todos los parámetros actuales del sistema"""
    return {
        "success": True,
        "data": {
            k: v for k, v in CONFIG.items()
            if k != "ESCENARIOS_EPC"
        }
    }

