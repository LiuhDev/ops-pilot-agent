package com.opspilot.mes.controller;

import com.opspilot.mes.dto.CreateWorkOrderRequest;
import com.opspilot.mes.dto.SwitchPumpRequest;
import com.opspilot.mes.dto.SwitchPumpResponse;
import com.opspilot.mes.dto.WorkOrderResponse;
import com.opspilot.mes.service.ActionOrderService;
import com.opspilot.mes.service.TelemetryService;
import jakarta.validation.Valid;
import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;
import java.util.List;
import java.util.Map;
import org.springframework.validation.annotation.Validated;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/api/mes/v1")
@Validated
public class MesController {

    private final TelemetryService telemetryService;
    private final ActionOrderService actionOrderService;

    public MesController(TelemetryService telemetryService, ActionOrderService actionOrderService) {
        this.telemetryService = telemetryService;
        this.actionOrderService = actionOrderService;
    }

    @GetMapping("/scada/{deviceModel}")
    public Map<String, Object> queryScadaMetrics(
            @PathVariable
            @Pattern(regexp = "^[A-Z0-9-]{3,32}$", message = "非法 deviceModel 格式")
            String deviceModel
    ) {
        return telemetryService.queryScadaMetrics(deviceModel);
    }

    @GetMapping("/plc/{plcModel}/channels/{channel}")
    public Map<String, Object> readPlcChannel(
            @PathVariable
            @Pattern(regexp = "^[A-Z0-9-]{3,32}$", message = "非法 plcModel 格式")
            String plcModel,
            @PathVariable
            @Pattern(regexp = "^[A-Z0-9-]{2,16}$", message = "非法 channel 格式")
            String channel
    ) {
        return telemetryService.readPlcChannel(plcModel, channel);
    }

    @GetMapping("/alerts")
    public Map<String, Object> listActiveAlerts(
            @RequestParam(name = "device_model", required = false)
            @Pattern(regexp = "^[A-Z0-9-]{3,32}$", message = "非法 device_model 格式")
            String deviceModel
    ) {
        return telemetryService.listActiveAlerts(deviceModel);
    }

    @PostMapping("/work-orders")
    public WorkOrderResponse createWorkOrder(
            @RequestHeader("Idempotency-Key")
            @NotBlank(message = "Idempotency-Key 不能为空")
            @Size(max = 128, message = "Idempotency-Key 长度不能超过 128")
            String idempotencyKey,
            @Valid @RequestBody CreateWorkOrderRequest request
    ) {
        return actionOrderService.createWorkOrder(idempotencyKey, request);
    }

    @GetMapping("/work-orders")
    public List<WorkOrderResponse> listWorkOrders() {
        return actionOrderService.listWorkOrders();
    }

    @PostMapping("/pumps/switch")
    public SwitchPumpResponse switchBackupPump(
            @RequestHeader("Idempotency-Key")
            @NotBlank(message = "Idempotency-Key 不能为空")
            @Size(max = 128, message = "Idempotency-Key 长度不能超过 128")
            String idempotencyKey,
            @Valid @RequestBody SwitchPumpRequest request
    ) {
        return actionOrderService.switchBackupPump(idempotencyKey, request);
    }
}
