# ---------- Stage 1: Maven + JDK 21 构建打包 ----------
FROM maven:3.9.9-eclipse-temurin-21-alpine AS builder

WORKDIR /build

# 1. 优先缓存 Maven 依赖层
COPY pom.xml .
RUN mvn dependency:go-offline -B

# 2. 拷贝源码打可执行 Fat JAR（单测在 CI/本地 mvn test 跑，镜像构建跳过提速）
COPY src ./src
RUN mvn clean package -DskipTests -B


# ---------- Stage 2: 精简 JRE 21 Alpine 运行镜像 (~170MB) ----------
FROM eclipse-temurin:21-jre-alpine AS runtime

WORKDIR /app

RUN addgroup -S app && adduser -S app -G app

COPY --from=builder --chown=app:app /build/target/ops-mes-service-*.jar /app/app.jar

USER app

EXPOSE 8081

# 容器感知 JVM 堆内存上限（遵守 cgroup 内存限制，防止被宿主机 OOMKill）
ENV JAVA_OPTS="-XX:MaxRAMPercentage=75.0 -Djava.security.egd=file:/dev/./urandom"

HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8081/health"]

# exec 让 java 成为 PID 1，直接接收 SIGTERM 实现 Spring Boot 优雅停机
ENTRYPOINT ["sh", "-c", "exec java ${JAVA_OPTS} -jar /app/app.jar"]
