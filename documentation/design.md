# Design documentation 

## Database schema 
### Description 
![db_schema](/documentation/DB_schema_SEEDGUARD.png)
Description of each table (what is stored, for what purpose...)

*specs*:    
- spec_id (uuid): unique identifier generated
- created_at (timestamptz): Timestamp of when the spec was registered in the database
- adapter_name (text): Name of the adapter being used (e.g. dummy or ecr)
- backbone_name (text): name of the specific model backbone used in the adpter (e.g. "linear" in dummy)  
- raw_config (jsonb): the full raw specification stored as a JSON blob   
- config_hash (text): a cryptographic hash of the configuration to uniquely identify and track this exact setup (computed from the raw file)  

This table stores the high-level experiment configuration provided by the user via the YAML file/dashboard's form. The `adapter_name` and `backbone_name` are duplicated out of the JSON only so you can filter without parsing it. A spec is immutable and never updated, and it's a separate table because one spec can be run many times. A same config would create the same hash, so submitting the same config twice reuses one row. 

*experiments*:
- experiment_id (uuid): unique identifier generated
- spec_id (uuid): FK, links an experiment to its specs
- status (text): the same values as for the job. Can take the following values : "completed", "failed", "queued", "cancelled" and "running"
- stopping (jsonb): the parameters for the scheduler (to decide when to stop the training), comes from the adapter 
- resources (jsonb): the parameters of the cluster nodes, also comes from the adpter. Used by the backend/runner to maximize the resources usage 
- cancel_requested (boolean): allow to differentiate between cancelled experiments initiated by the user or by an error of the system 
- lease_holder (text): agent id that is running the experiment "right now", set by the lease query. For instance, if agent A crashes, its leases expires (after heartbeat fails), agent B picks the experiment up. The real holder is B even though `target_agent` might have been A or NULL
- lease_expires_at (timestamptz): give the time until when the lease is valid, function heartbeat extends this period
- stop_info (jsonb): never None, if there is no stopping activated then it will finish when all seeds are trained/evaluated and the reason will be `ran_all_listed_seeds`. 
- target_agent(text): FK, links an experiment to the agent that runned its jobs, IMPORTANT NUANCE: is where the user wants the experiment to run, it doesn't change. That's the difference if the `lease_holder`. For instance, target_agent is NULL for "run anywhere".
- created_at (timestamptz): Timestamp of when the experiment was registered in the database
- updated_at (timestamptz): Timestamp of when the experiment has a change of status, is the time of completion when the status of the experiment become "completed"

This table represent an experiment, that is to say a run of a spec. It carries 3 kind of data: 
- **Lifecycle**: status, created_at, updated_at.
- **Work-queue state**: lease_holder, lease_expires_at and cancel_requested. The lease is the crash-safety mechanism. If the agent dies, the lease expires and another lease call re-queues the experiment.
- **A snapshot of the rules**: stopping and resources, copied from the manifest at creation. This is what makes the rule effectively pre-registered: editing a manifest later can't change a running or past experiment, and you can always say which rule produced a result. That's why these data are not stored in the *specs* table or a potential *adapters* table

*experiment_jobs*:
- id (uuid): unique identifier generated for this specific execution 
- experiment_id (uuid): links this result back to its parent experiment in the *experiments* table. Reminder: inside 1 experiment, there may be several jobs (=training seeds). One job creates one checkpoint.
- train_seed (int): the specific training seed used for this run 
- attempt (int): part of the primary key so that if a job ended without a result file and the agent resubmitted it (with --exclude), a retried seed shows two entries (one failed, one succeeded).
- status (text): execution status of the job, is basically an enum that has not been enforced. Can take the following values : "running", "completed", "failed", "queued", "cancelled"
- result_blob (jsonb): flexible storage for evaluation metrics and results (the metrics chosen can vary)
- created_at (timestamptz): timestamp of when the job result was recorded

This table stores the output of individual training runs for specific training seeds. Inside `result_blob`, it also stores the evaluation of each infer seed for each training seed(=checkpoint). So, one row per finished training seed attempt. `result_blob` holds the runner's JSON unchanged, so the database never needs to know the adapter's metric names. That is what keeps it model-agnostic. Rows are append-only. 

*agents*:
- agent_id (text): unique identifier for the agent that defaults to  <user>@<hostname>
- adapters (jsonb): a list of which adapters are used by this agent
- checkpoints (jsonb): list of the checkpoints stored on this cluster (cluster equivalent to agent, because one agent lives on one cluster)
- last_seen_at (timestamptz): last time called 
- created_at (timestamptz): first time it's used (log purpose)

This table helps implement the multi-agent routing system, allowing our system to be more scalable: multiple trainings and/or evaluation can be runned at the same time. It is a registry of connected agents. 

*ledger_entries*:
- sequence_id (bigserial): strictly sequential (and auto-incremental), allows to know that for instance entry #5 must point to entry #4 via prev_hash. Exists for database performance, concurrency and canonical ordering purposes. For instance, concurrency wise, this database sequence acts as atomic gatekeeper, if two jobs or actions are run simultaneously.  
- entry_id (uuid): unique identifier for the ledger entry, useful for external API references if needed
- timestamp (timestamptz): the exact time the ledger entry was appended
- event_type (text): should behave as an enum, categorizes what happened, e.g "REGISTER_SPEC"... **TBD**
- payload (jsonb): data snapshot being recorded, can be a copy of the spec ID, resukt status, etc 
- prev_hash (text): cryptographic hash of the preceding row in the ledger (sequence_id - 1), makes the blockchain 
- current_has (text): The cryptographic hash calculated from combining prev_hash + payload + timestamp. If anyone alters a past row in the database, this hash won't match anymore, instantly exposing the tampering

This table is a ledger (= a digital record of all logs, each new row is linked to the previous one using cryptography, making past entries nearly impossible to change). Part of the security aspect of the project. 
It's not directly linked to the rest of the schema for several reasons : 
- immutability: entries are append-only, a foreign key constraint with cascade options could delete an entry and break the historical trail. 
- ledger tracks all kind of events, some of them might not map to a row in an another table like `specs`   
However, it is still tied to the database via its payload (that should include the spec_id or config_hash)


### Remarks 

Several normalization issues can be noticed :
- 1NF (first normal form) requires that every column holds atomic (indivisible) values and that there are no repeating groups or arrays. Would have been fine if we treated the JSON documents as an opque immutable blob like for the `payload` in the *ledger_entries* table. However, we do need to parse and/or update partially the other ones. We justify that 
- No 2NF violation, since all of our tables use single-column primary keys (*experiment_jobs* has a composite unique constraint but only one actual primary key that is the surrogate key `id`)
- Concerning 3NF (2NF + no transitive dependencies, non-key columns should not depend on other non-key columns):
    - in *specs*, `adapter_name` and `backbone_name` depend on `raw_config` since they are extracted, duplicated from it for easier indexing, that's **denormalization** which would be acceptable in that case since rows from *specs* are append-only.
    - in *experiments*, some attributes only apply when `status='running'` or `'completed'`. In pure 3NF designs, state-dependent attributes that are NULL for most of a row's lifecycle are often separated. However keeping them together here is standard practice for job queues. 
    - in *ledger_entries*, storing a computed hash, derived from other attributes (case of `current_hash`), is a a technical 3NF violation, but necessary for a hash-chained ledger


But we have to consider that the schema evolved several times and the current (and final) version is the result of a trade-off between a functional database and backend, and the time limitation that prevented from huge refactoring. 
We could have implemented an adapter table, with an id, its name, its supported backbone models name, the stopping rule and resources but it would have meant that modifying the stopping and resources parameters at any point would break the historical continuity.    
We had an `experiment_decisions` table implemented but we chose to drop it in order to simplify a bit the system. Indeed we were already storing stop_info in `experiments` table, but it was not completely a duplication of data since we are now losing the logs of when there is no stopping (=the decision was to run).  
Finally, we chose to use the jsonb type since most of the stored data under this type has several formats possible. And yet, it's worth bearing in mind that we could have normalized `resources`, `stopping`, `stop_info` (inside *experiments*) and `adapters`, `checkpoints` (inside *agents*).


## Azure 

Azure is a cloud service. In our project, we use it to host the backend and the database

## Key components 
### Agent 

**Beware** : this is not an AI agent, it means : ""

### Adapters

### Scheduler

### Runner 

## Architecture Schema

## Workflow 

## Singularity 

Singularity is a container platform. We build containers using Singularity from definition file (`.def`), and then run them on AI-LAB, the university clusters.
AS already mentionned in the report, we use it so that it's scalable (software portable and reproducible). 

Since we use multiple agents, we need reproducible, verifiable and production-quality containers. That's why we are building SIF files (images) from Singularity definition files. 

Several entities are coded inside images: 
- the adapters (dummy, ecr...)
- 


As described in the Security part, Singularity also contributes to make our system more secure. 

## 3 main axes 

Recap the features implemented for each part of the project + various remarks (for instance what is lacking, ideas for potential further development)

### Scalability 

Ok guys, good news, we are completely done with infra work, just need someone to review and merge my PRs and do a migration for the agents table and then we can all use our own accounts to create experiments. I have created a document that can be used (once the PRs are merged and tested) and the good part about all of this is that it greatly improves all three aspects of our project. It makes it more scalable because we can use multiple agents at once, more secure thanks to the agent id and token pair identity check and more usable (especially if we consider this as an open source project where any user could login with PAT on their server and spin up their own agent). So good for both functionality and worth a report mention. Besides support for more models and datasets (aka more adapters) everything is in place for scalability, but if I miss something and it's not like that, let me know. Other than that still some work to do on security, databases, cleanup and the big scary one which is the report, so we need all hands on deck for this last 2 weeks (time to tryhard guys). The more detailed and polished document has been pushed on main (praise Claude), but the original which is my clumsy handwritten one I can put here, follow mine and if something doesn't work default to the one in the repo.

### Usability 

#### What is missing ? 

[17:10, 09/12/2026] Cosmin: Tbh now thinking about it, it would be better if we were to have a tab where we display each seed and what kind of config it was trained on and store each seed in the db
[17:10, 09/12/2026] Cosmin: We won't have time to do this probably
[17:10, 09/12/2026] Cosmin: But we can mention it
[17:10, 09/12/2026] Cosmin: Because right now when I look at a seed I don't know what adapter this used, what batch size it used, if it had masking enabled or not
[17:11, 09/12/2026] Cosmin: But again, this is advanced stuff and we can mention it in the report

### Security 

SIF supports security and integrity through the ability to cryptographically sign a container, creating a signature block within the SIF file which can guarantee immutability and provide accountability as to who signed it

prevent users from escalating privileges once they are inside of a container