-- InsightOps AI — PostgreSQL initialization script
-- Executed on fresh database initialization via /docker-entrypoint-initdb.d/.

CREATE EXTENSION IF NOT EXISTS pg_trgm;

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'insightops_ro') THEN
        CREATE ROLE insightops_ro LOGIN PASSWORD 'insightops_ro_dev';
    END IF;
END
$$;

ALTER ROLE insightops_ro SET default_transaction_read_only = on;
ALTER ROLE insightops_ro SET statement_timeout = '5s';

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON DATABASE insightops FROM insightops_ro;
GRANT CONNECT ON DATABASE insightops TO insightops_ro;
GRANT USAGE ON SCHEMA public TO insightops_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO insightops_ro;

ALTER DEFAULT PRIVILEGES FOR ROLE insightops IN SCHEMA public
    GRANT SELECT ON TABLES TO insightops_ro;

-- Dedicated test database so destructive integration tests never touch local dev data.
SELECT 'CREATE DATABASE insightops_test OWNER insightops'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'insightops_test')\gexec

\connect insightops_test

CREATE EXTENSION IF NOT EXISTS pg_trgm;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON DATABASE insightops_test FROM insightops_ro;
GRANT CONNECT ON DATABASE insightops_test TO insightops_ro;
GRANT USAGE ON SCHEMA public TO insightops_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO insightops_ro;

ALTER DEFAULT PRIVILEGES FOR ROLE insightops IN SCHEMA public
    GRANT SELECT ON TABLES TO insightops_ro;
