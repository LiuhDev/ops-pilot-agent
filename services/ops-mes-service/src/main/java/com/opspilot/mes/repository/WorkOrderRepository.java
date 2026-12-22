package com.opspilot.mes.repository;

import com.opspilot.mes.entity.WorkOrderEntity;
import java.util.List;
import java.util.Optional;
import org.springframework.data.jpa.repository.JpaRepository;

public interface WorkOrderRepository extends JpaRepository<WorkOrderEntity, Long> {

    Optional<WorkOrderEntity> findByIdempotencyKey(String idempotencyKey);

    List<WorkOrderEntity> findAllByOrderByCreatedAtDesc();
}
