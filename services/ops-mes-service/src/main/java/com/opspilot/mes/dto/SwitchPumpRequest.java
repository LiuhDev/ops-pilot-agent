package com.opspilot.mes.dto;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.Pattern;
import jakarta.validation.constraints.Size;

public record SwitchPumpRequest(
        @NotBlank(message = "device_model 不能为空")
        @Pattern(regexp = "^[A-Z0-9-]{3,32}$", message = "非法 device_model 格式")
        String deviceModel,

        @NotBlank(message = "target_pump 不能为空")
        @Pattern(regexp = "^[A-Z0-9-]{3,32}$", message = "非法 target_pump 格式")
        String targetPump,

        @NotBlank(message = "reason 不能为空")
        @Size(max = 500, message = "reason 长度不能超过 500 字符")
        String reason
) {
}
