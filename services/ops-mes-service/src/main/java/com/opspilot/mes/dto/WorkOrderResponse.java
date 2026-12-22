package com.opspilot.mes.dto;

import java.time.Instant;

public record WorkOrderResponse(
        String workOrderId,
        String deviceModel,
        String priority,
        String summary,
        String actionPlan,
        String status,
        boolean idempotentReplay,
        Instant createdAt
) {
}
