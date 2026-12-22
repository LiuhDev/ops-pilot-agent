package com.opspilot.mes.repository;

import com.opspilot.mes.entity.PumpCommandEntity;
import java.util.Optional;
import org.springframework.data.jpa.repository.JpaRepository;

public interface PumpCommandRepository extends JpaRepository<PumpCommandEntity, Long> {

    Optional<PumpCommandEntity> findByIdempotencyKey(String idempotencyKey);
}
