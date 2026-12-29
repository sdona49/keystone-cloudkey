\timing on
set jit=off;
create table emb(id serial primary key, v vector(768));
insert into emb(v) select (select array_agg(x)::vector(768) from (select random()-0.5+0*i as x from generate_series(1,768)) s) from generate_series(1,20000) i;
create temp table q as select v from emb where id=777;
\echo exact scan of 20000 vectors
select id, round((v <=> (select v from q))::numeric,4) from emb order by v <=> (select v from q) limit 3;
select id from emb order by v <=> (select v from q) limit 3;
set maintenance_work_mem='128MB';
\echo HNSW index on 2000 vectors
create table small as select * from emb limit 2000;
create index on small using hnsw (v vector_cosine_ops);
set enable_seqscan=off;
select id from small order by v <=> (select v from q) limit 3;
select pg_size_pretty(pg_relation_size('emb')+coalesce(pg_total_relation_size((select reltoastrelid from pg_class where relname='emb')),0));
