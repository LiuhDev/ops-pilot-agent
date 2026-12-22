package com.opspilot.mes.service;

import com.opspilot.mes.dto.CreateWorkOrderRequest;
import com.opspilot.mes.dto.SwitchPumpRequest;
import com.opspilot.mes.dto.SwitchPumpResponse;
import com.opspilot.mes.dto.WorkOrderResponse;
import com.opspilot.mes.entity.PumpCommandEntity;
import com.opspilot.mes.entity.WorkOrderEntity;
import com.opspilot.mes.repository.PumpCommandRepository;
import com.opspilot.mes.repository.WorkOrderRepository;
import java.time.Instant;
import java.util.List;
import java.util.Locale;
import java.util.Optional;
import java.util.UUID;
import org.springframework.dao.DataIntegrityViolationException;
import org.springframework.stereotype.Service;

@Service
public class ActionOrderService {

    private final WorkOrderRepository workOrderRepository;
    private final PumpCommandRepository pumpCommandRepository;

    public ActionOrderService(
            WorkOrderRepository workOrderRepository,
            PumpCommandRepository pumpCommandRepository
    ) {
        this.workOrderRepository = workOrderRepository;
        this.pumpCommandRepository = pumpCommandRepository;
    }

    /**
     * 幂等建单：先查 -> 唯一索引落库 -> 并发冲突 DataIntegrityViolationException 优雅回查。
     * 注意：外层方法有意不加 @Transactional，避免唯一索引冲突污染外层 Hibernate 事务导致 UnexpectedRollbackException。
     */
    public WorkOrderResponse createWorkOrder(String idempotencyKey, CreateWorkOrderRequest req) {
        Optional<WorkOrderEntity> existing = workOrderRepository.findByIdempotencyKey(idempotencyKey);
        if (existing.isPresent()) {
            return toWorkOrderResponse(existing.get(), true);
        }

        WorkOrderEntity entity = new WorkOrderEntity(
                "WO-" + shortCode(),
                idempotencyKey,
                req.deviceModel(),
                req.priority(),
                req.summary(),
                req.actionPlan(),
                "CREATED",
                Instant.now()
        );
        try {
            WorkOrderEntity saved = workOrderRepository.saveAndFlush(entity);
            return toWorkOrderResponse(saved, false);
        } catch (DataIntegrityViolationException ex) {
            return workOrderRepository.findByIdempotencyKey(idempotencyKey)
                    .map(e -> toWorkOrderResponse(e, true))
                    .orElseThrow(() -> ex);
        }
    }

    public SwitchPumpResponse switchBackupPump(String idempotencyKey, SwitchPumpRequest req) {
        Optional<PumpCommandEntity> existing = pumpCommandRepository.findByIdempotencyKey(idempotencyKey);
        if (existing.isPresent()) {
            return toPumpResponse(existing.get(), true);
        }

        PumpCommandEntity entity = new PumpCommandEntity(
                "CMD-" + shortCode(),
                idempotencyKey,
                req.deviceModel(),
                req.targetPump(),
                req.reason(),
                "SWITCHED",
                Instant.now()
        );
        try {
            PumpCommandEntity saved = pumpCommandRepository.saveAndFlush(entity);
            return toPumpResponse(saved, false);
        } catch (DataIntegrityViolationException ex) {
            return pumpCommandRepository.findByIdempotencyKey(idempotencyKey)
                    .map(e -> toPumpResponse(e, true))
                    .orElseThrow(() -> ex);
        }
    }

    public List<WorkOrderResponse> listWorkOrders() {
        return workOrderRepository.findAllByOrderByCreatedAtDesc().stream()
                .map(e -> toWorkOrderResponse(e, false))
                .toList();
    }

    private static String shortCode() {
        return UUID.randomUUID().toString().replace("-", "").substring(0, 6).toUpperCase(Locale.ROOT);
    }

    private static WorkOrderResponse toWorkOrderResponse(WorkOrderEntity e, boolean replay) {
        return new WorkOrderResponse(
                e.getWorkOrderId(),
                e.getDeviceModel(),
                e.getPriority(),
                e.getSummary(),
                e.getActionPlan(),
                e.getStatus(),
                replay,
                e.getCreatedAt()
        );
    }

    private static SwitchPumpResponse toPumpResponse(PumpCommandEntity e, boolean replay) {
        return new SwitchPumpResponse(
                e.getCommandId(),
                e.getDeviceModel(),
                e.getTargetPump(),
                e.getReason(),
                e.getStatus(),
                replay,
                e.getCreatedAt()
        );
    }
}
