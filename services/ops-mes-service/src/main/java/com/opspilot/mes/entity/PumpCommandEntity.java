package com.opspilot.mes.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import java.time.Instant;

@Entity
@Table(name = "mes_pump_commands")
public class PumpCommandEntity {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "command_id", nullable = false, unique = true, length = 32)
    private String commandId;

    @Column(name = "idempotency_key", nullable = false, unique = true, length = 128)
    private String idempotencyKey;

    @Column(name = "device_model", nullable = false, length = 32)
    private String deviceModel;

    @Column(name = "target_pump", nullable = false, length = 32)
    private String targetPump;

    @Column(name = "reason", nullable = false, length = 512)
    private String reason;

    @Column(name = "status", nullable = false, length = 32)
    private String status;

    @Column(name = "created_at", nullable = false)
    private Instant createdAt;

    protected PumpCommandEntity() {
    }

    public PumpCommandEntity(
            String commandId,
            String idempotencyKey,
            String deviceModel,
            String targetPump,
            String reason,
            String status,
            Instant createdAt
    ) {
        this.commandId = commandId;
        this.idempotencyKey = idempotencyKey;
        this.deviceModel = deviceModel;
        this.targetPump = targetPump;
        this.reason = reason;
        this.status = status;
        this.createdAt = createdAt;
    }

    public Long getId() {
        return id;
    }

    public String getCommandId() {
        return commandId;
    }

    public String getIdempotencyKey() {
        return idempotencyKey;
    }

    public String getDeviceModel() {
        return deviceModel;
    }

    public String getTargetPump() {
        return targetPump;
    }

    public String getReason() {
        return reason;
    }

    public String getStatus() {
        return status;
    }

    public Instant getCreatedAt() {
        return createdAt;
    }
}
