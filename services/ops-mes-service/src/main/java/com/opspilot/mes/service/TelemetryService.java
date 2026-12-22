package com.opspilot.mes.service;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class TelemetryService {

    private final Map<String, Map<String, Object>> scadaSnapshots;
    private final Map<String, Map<String, Object>> plcChannels;
    private final List<Map<String, Object>> activeAlerts;

    public TelemetryService() {
        this.scadaSnapshots = Map.of(
                "MTR-300", orderedMap(
                        "device_model", "MTR-300",
                        "workshop", "3号车间",
                        "winding_temp_c", 88.4,
                        "coolant_flow_lpm", 6.8,
                        "filter_dp_mpa", 0.19,
                        "vibration_rms_mms", 1.6,
                        "current_a", 32.4,
                        "active_code", "ERR_COOL_04"
                ),
                "VFD-800", orderedMap(
                        "device_model", "VFD-800",
                        "workshop", "2号车间",
                        "dc_bus_voltage_v", 818.0,
                        "decel_time_p0_18_s", 4.0,
                        "braking_resistor_ohm", "OPEN_CIRCUIT",
                        "input_voltage_v", 384.0,
                        "active_code", "ERR_VFD_09"
                ),
                "PLC-S7-1500", orderedMap(
                        "device_model", "PLC-S7-1500",
                        "workshop", "3号车间",
                        "cpu_status", "RUN",
                        "io_fault_channels", List.of("AI-02"),
                        "active_code", "ALM_AI_WIRE_BREAK"
                ),
                "PMP-200", orderedMap(
                        "device_model", "PMP-200",
                        "workshop", "3号车间",
                        "outlet_flow_lpm", 6.8,
                        "outlet_pressure_mpa", 0.31,
                        "filter_dp_mpa", 0.19,
                        "active_code", "ERR_COOL_04"
                ),
                "CMP-500", orderedMap(
                        "device_model", "CMP-500",
                        "workshop", "1号车间",
                        "discharge_temp_c", 103.5,
                        "oil_sep_dp_mpa", 0.11,
                        "active_code", "ALM_CMP_18"
                )
        );

        this.plcChannels = Map.of(
                "PLC-S7-1500:AI-02", orderedMap(
                        "plc_model", "PLC-S7-1500",
                        "channel", "AI-02",
                        "sensor", "冷却管路出口压力传感器 (4~20mA)",
                        "raw_value", -27648,
                        "loop_current_ma", 1.1,
                        "diagnosis_hint", "低于 3.6mA 断线阈值，处于下溢/断线状态"
                )
        );

        this.activeAlerts = List.of(
                orderedMap(
                        "alert_id", "ALT-1001",
                        "device_model", "MTR-300",
                        "code", "ERR_COOL_04",
                        "level", "WARN",
                        "message", "冷却水流量 6.8 L/min 低于 8.0 L/min 告警阈值"
                ),
                orderedMap(
                        "alert_id", "ALT-1002",
                        "device_model", "VFD-800",
                        "code", "ERR_VFD_09",
                        "level", "CRITICAL",
                        "message", "主轴换刀急减速直流母线冲至 818V 过压跳闸"
                ),
                orderedMap(
                        "alert_id", "ALT-1003",
                        "device_model", "PLC-S7-1500",
                        "code", "ALM_AI_WIRE_BREAK",
                        "level", "WARN",
                        "message", "通道 AI-02 模拟量下溢 -27648"
                ),
                orderedMap(
                        "alert_id", "ALT-1004",
                        "device_model", "CMP-500",
                        "code", "ALM_CMP_18",
                        "level", "WARN",
                        "message", "空压机排气温度 103.5°C 超过 100°C 阈值"
                )
        );
    }

    public Map<String, Object> queryScadaMetrics(String deviceModel) {
        String normalized = deviceModel.toUpperCase(Locale.ROOT);
        Map<String, Object> snapshot = scadaSnapshots.get(normalized);
        Map<String, Object> resp = new LinkedHashMap<>();
        if (snapshot != null) {
            resp.put("found", true);
            resp.putAll(snapshot);
        } else {
            resp.put("found", false);
            resp.put("device_model", deviceModel);
            resp.put("message", "SCADA 无该设备实时遥测");
        }
        return resp;
    }

    public Map<String, Object> readPlcChannel(String plcModel, String channel) {
        String key = plcModel.toUpperCase(Locale.ROOT) + ":" + channel.toUpperCase(Locale.ROOT);
        Map<String, Object> data = plcChannels.get(key);
        Map<String, Object> resp = new LinkedHashMap<>();
        if (data != null) {
            resp.put("found", true);
            resp.putAll(data);
        } else {
            resp.put("found", false);
            resp.put("plc_model", plcModel);
            resp.put("channel", channel);
            resp.put("message", "PLC channel 无该设备数据");
        }
        return resp;
    }

    public Map<String, Object> listActiveAlerts(String deviceModel) {
        List<Map<String, Object>> filtered;
        if (deviceModel != null && !deviceModel.isBlank()) {
            String target = deviceModel.toUpperCase(Locale.ROOT);
            filtered = activeAlerts.stream()
                    .filter(a -> target.equalsIgnoreCase(String.valueOf(a.get("device_model"))))
                    .toList();
        } else {
            filtered = activeAlerts;
        }
        Map<String, Object> resp = new LinkedHashMap<>();
        resp.put("count", filtered.size());
        resp.put("alerts", filtered);
        return resp;
    }

    private static Map<String, Object> orderedMap(Object... kv) {
        Map<String, Object> map = new LinkedHashMap<>();
        for (int i = 0; i < kv.length; i += 2) {
            map.put((String) kv[i], kv[i + 1]);
        }
        return map;
    }
}
