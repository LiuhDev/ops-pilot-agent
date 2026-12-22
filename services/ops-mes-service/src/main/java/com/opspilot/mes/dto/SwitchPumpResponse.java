package com.opspilot.mes.dto;

import java.time.Instant;

public record SwitchPumpResponse(
        String commandId,
        String deviceModel,
        String targetPump,
        String reason,
        String status,
        boolean idempotentReplay,
        Instant createdAt
) {
}
