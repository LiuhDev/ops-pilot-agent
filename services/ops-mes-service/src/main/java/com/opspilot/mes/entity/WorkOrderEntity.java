package com.opspilot.mes.entity;

import jakarta.persistence.Column;
import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;
import jakarta.persistence.Table;
import java.time.Instant;

@Entity
@Table(name = "mes_work_orders")
public class WorkOrderEntity {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    @Column(name = "work_order_id", nullable = false, unique = true, length = 32)
    private String workOrderId;

    @Column(name = "idempotency_key", nullable = false, unique = true, length = 128)
    private String idempotencyKey;

    @Column(name = "device_model", nullable = false, length = 32)
    private String deviceModel;

    @Column(name = "priority", nullable = false, length = 8)
    private String priority;

    @Column(name = "summary", nullable = false, length = 256)
    private String summary;

    @Column(name = "action_plan", nullable = false, columnDefinition = "TEXT")
    private String actionPlan;

    @Column(name = "status", nullable = false, length = 32)
    private String status;

    @Column(name = "created_at", nullable = false)
    private Instant createdAt;

    protected WorkOrderEntity() {
    }

    public WorkOrderEntity(
            String workOrderId,
            String idempotencyKey,
            String deviceModel,
            String priority,
            String summary,
            String actionPlan,
            String status,
            Instant createdAt
    ) {
        this.workOrderId = workOrderId;
        this.idempotencyKey = idempotencyKey;
        this.deviceModel = deviceModel;
        this.priority = priority;
        this.summary = summary;
        this.actionPlan = actionPlan;
        this.status = status;
        this.createdAt = createdAt;
    }

    public Long getId() {
        return id;
    }

    public String getWorkOrderId() {
        return workOrderId;
    }

    public String getIdempotencyKey() {
        return idempotencyKey;
    }

    public String getDeviceModel() {
        return deviceModel;
    }

    public String getPriority() {
        return priority;
    }

    public String getSummary() {
        return summary;
    }

    public String getActionPlan() {
        return actionPlan;
    }

    public String getStatus() {
        return status;
    }

    public Instant getCreatedAt() {
        return createdAt;
    }
}
