package com.opspilot.mes.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

public record CreateWorkOrderRequest(
        @NotBlank(message = "device_model 不能为空")
        @Pattern(regexp = "^[A-Z0-9-]{3,32}$", message = "非法 device_model 格式，仅允许大写字母、数字与连字符")
        String deviceModel,

        @NotBlank(message = "priority 不能为空")
        @Pattern(regexp = "^P[0-3]$", message = "priority 仅允许 P0/P1/P2/P3")
        String priority,

        @NotBlank(message = "summary 不能为空")
        @Size(max = 200, message = "summary 长度不能超过 200 字符")
        String summary,

        @NotBlank(message = "action_plan 不能为空")
        @Size(max = 2000, message = "action_plan 长度不能超过 2000 字符")
        String actionPlan
) {
}
