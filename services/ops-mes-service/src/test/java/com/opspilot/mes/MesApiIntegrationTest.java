package com.opspilot.mes;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.opspilot.mes.config.MesApiKeyFilter;
import com.opspilot.mes.dto.CreateWorkOrderRequest;
import com.opspilot.mes.dto.WorkOrderResponse;
import com.opspilot.mes.repository.PumpCommandRepository;
import com.opspilot.mes.repository.WorkOrderRepository;
import com.opspilot.mes.service.ActionOrderService;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.test.context.ActiveProfiles;
import org.springframework.test.web.servlet.MockMvc;

@SpringBootTest
@AutoConfigureMockMvc
@ActiveProfiles("test")
class MesApiIntegrationTest {

    private static final String TEST_API_KEY = "test-mes-secret";

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private ObjectMapper objectMapper;

    @Autowired
    private WorkOrderRepository workOrderRepository;

    @Autowired
    private PumpCommandRepository pumpCommandRepository;

    @Autowired
    private ActionOrderService actionOrderService;

    @BeforeEach
    void cleanDb() {
        workOrderRepository.deleteAll();
        pumpCommandRepository.deleteAll();
    }

    @Test
    void healthEndpointIsPublicWithoutApiKey() throws Exception {
        mockMvc.perform(get("/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("ok"))
                .andExpect(jsonPath("$.service").value("ops-mes-service"));
    }

    @Test
    void missingOrWrongApiKeyReturns401() throws Exception {
        mockMvc.perform(get("/api/mes/v1/alerts"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error").value("UNAUTHORIZED"));

        mockMvc.perform(get("/api/mes/v1/alerts").header(MesApiKeyFilter.API_KEY_HEADER, "wrong-key"))
                .andExpect(status().isUnauthorized())
                .andExpect(jsonPath("$.error").value("UNAUTHORIZED"));
    }

    @Test
    void injectionPayloadInPathAndBodyIsBlockedWith400() throws Exception {
        mockMvc.perform(get("/api/mes/v1/scada/MTR-300'OR'1")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error").value("VALIDATION_FAILED"));

        mockMvc.perform(get("/api/mes/v1/alerts")
                        .param("device_model", "MTR-300;DROP")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error").value("VALIDATION_FAILED"));

        String maliciousBody = """
                {
                  "device_model": "VFD-800'; DROP TABLE mes_work_orders;--",
                  "priority": "P9",
                  "summary": "inject",
                  "action_plan": "inject"
                }
                """;
        mockMvc.perform(post("/api/mes/v1/work-orders")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header("Idempotency-Key", "inject-1")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(maliciousBody))
                .andExpect(status().isBadRequest())
                .andExpect(jsonPath("$.error").value("VALIDATION_FAILED"));

        assertThat(workOrderRepository.count()).isZero();
    }

    @Test
    void readOnlyScadaPlcAndAlertsMatchPythonContract() throws Exception {
        mockMvc.perform(get("/api/mes/v1/scada/MTR-300")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.found").value(true))
                .andExpect(jsonPath("$.winding_temp_c").value(88.4))
                .andExpect(jsonPath("$.coolant_flow_lpm").value(6.8));

        mockMvc.perform(get("/api/mes/v1/plc/PLC-S7-1500/channels/AI-02")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.found").value(true))
                .andExpect(jsonPath("$.raw_value").value(-27648))
                .andExpect(jsonPath("$.loop_current_ma").value(1.1));

        mockMvc.perform(get("/api/mes/v1/alerts")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.count").value(4));

        mockMvc.perform(get("/api/mes/v1/alerts")
                        .param("device_model", "VFD-800")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.count").value(1))
                .andExpect(jsonPath("$.alerts[0].code").value("ERR_VFD_09"));
    }

    @Test
    void createWorkOrderIsIdempotentAcrossRetries() throws Exception {
        String body = """
                {
                  "device_model": "VFD-800",
                  "priority": "P2",
                  "summary": "VFD-800 制动电阻开路夜班检修",
                  "action_plan": "夜班窗口停机更换制动电阻并复测直流母线电压"
                }
                """;

        String firstRaw = mockMvc.perform(post("/api/mes/v1/work-orders")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header("Idempotency-Key", "thr-vfd-001:action_executor")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(body))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("CREATED"))
                .andExpect(jsonPath("$.idempotent_replay").value(false))
                .andReturn().getResponse().getContentAsString();

        String secondRaw = mockMvc.perform(post("/api/mes/v1/work-orders")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header("Idempotency-Key", "thr-vfd-001:action_executor")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(body))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.idempotent_replay").value(true))
                .andReturn().getResponse().getContentAsString();

        JsonNode first = objectMapper.readTree(firstRaw);
        JsonNode second = objectMapper.readTree(secondRaw);
        assertThat(second.get("work_order_id").asText()).isEqualTo(first.get("work_order_id").asText());
        assertThat(workOrderRepository.count()).isEqualTo(1);
    }

    @Test
    void switchBackupPumpIsIdempotentAcrossRetries() throws Exception {
        String body = """
                {
                  "device_model": "MTR-300",
                  "target_pump": "PMP-900-B",
                  "reason": "冷却流量跌至 6.8 L/min 需切备用泵"
                }
                """;

        String firstRaw = mockMvc.perform(post("/api/mes/v1/pumps/switch")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header("Idempotency-Key", "thr-pump-001:action_executor")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(body))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("SWITCHED"))
                .andExpect(jsonPath("$.idempotent_replay").value(false))
                .andReturn().getResponse().getContentAsString();

        String secondRaw = mockMvc.perform(post("/api/mes/v1/pumps/switch")
                        .header(MesApiKeyFilter.API_KEY_HEADER, TEST_API_KEY)
                        .header("Idempotency-Key", "thr-pump-001:action_executor")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(body))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.idempotent_replay").value(true))
                .andReturn().getResponse().getContentAsString();

        assertThat(objectMapper.readTree(secondRaw).get("command_id").asText())
                .isEqualTo(objectMapper.readTree(firstRaw).get("command_id").asText());
        assertThat(pumpCommandRepository.count()).isEqualTo(1);
    }

    @Test
    void concurrentDoubleClickSameIdempotencyKeyCreatesSingleWorkOrder() throws Exception {
        CreateWorkOrderRequest req = new CreateWorkOrderRequest(
                "VFD-800", "P1", "并发连点防重测试", "验证 UNIQUE 唯一索引 + 异常优雅回查"
        );
        CountDownLatch ready = new CountDownLatch(2);
        CountDownLatch go = new CountDownLatch(1);

        try (ExecutorService pool = Executors.newFixedThreadPool(2)) {
            Future<WorkOrderResponse> f1 = pool.submit(() -> {
                ready.countDown();
                go.await();
                return actionOrderService.createWorkOrder("concurrent-key-1", req);
            });
            Future<WorkOrderResponse> f2 = pool.submit(() -> {
                ready.countDown();
                go.await();
                return actionOrderService.createWorkOrder("concurrent-key-1", req);
            });

            ready.await();
            go.countDown();

            WorkOrderResponse r1 = f1.get();
            WorkOrderResponse r2 = f2.get();

            assertThat(r1.workOrderId()).isEqualTo(r2.workOrderId());
            assertThat(workOrderRepository.count()).isEqualTo(1);
            // 必然恰好一笔首次创建、一笔幂等重放
            assertThat(r1.idempotentReplay() ^ r2.idempotentReplay()).isTrue();
        }
    }
}
