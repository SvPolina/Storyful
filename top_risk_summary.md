# Top Risk Summary

## Top 10 Highest-Severity Posts

### 1. [p_00051] Security & Physical Threats — S4
- **Excerpt**: Threats posted against MetroTel staff. This needs urgent escalation. screenshots?...
- **Risk type**: confirmed
- **Severity score**: 100
- **Confidence**: 90
- **Evidence**: `method=rag; signals=platform:x,nn_similarity:0.51,lda_topic:security_threats:posted+staff,cluster:12_misinfo_imperso; retrieved=3; rubric=S4_physical_threat`

### 2. [p_00676] Security & Physical Threats — S4
- **Excerpt**: Threats posted against BlueRiver Airlines staff. This needs urgent escalation. #breaking...
- **Risk type**: confirmed
- **Severity score**: 100
- **Confidence**: 90
- **Evidence**: `method=rag; signals=platform:x,nn_similarity:0.5,lda_topic:security_threats:posted+staff,cluster:20_misinfo_imperso; retrieved=3; rubric=S4_physical_threat`

### 3. [p_00013] Financial Crime & Integrity — S4
- **Excerpt**: Confirmed: AcmeBankUK sanctioned for AML failures. This is critical. https://example.com/JDBld6DYye ...
- **Risk type**: confirmed
- **Severity score**: 99
- **Confidence**: 70
- **Evidence**: `method=rag; signals=platform:youtube,nn_similarity:0.49,lda_topic:product_reliability:volt+energy,cluster:19_misinfo_imperso; retrieved=3; rubric=S4_financial_misconduct`

### 4. [p_00832] Financial Crime & Integrity — S4
- **Excerpt**: Confirmed: Acme Bank sanctioned for AML failures. This is critical. https://short.ly/cas6YoUEgZ...
- **Risk type**: confirmed
- **Severity score**: 98
- **Confidence**: 70
- **Evidence**: `method=rag; signals=platform:reddit,nn_similarity:0.52,lda_topic:product_reliability:volt+energy,lda_topic:legal_regulatory:acme+bank,cluster:19_misinfo_imperso; retrieved=3; rubric=S4_financial_misconduct`

### 5. [p_01098] Security & Physical Threats — S4
- **Excerpt**: Threats posted against NorthStar staff. This needs urgent escalation....
- **Risk type**: allegation
- **Severity score**: 98
- **Confidence**: 90
- **Evidence**: `method=rag; signals=platform:youtube,nn_similarity:0.54,lda_topic:security_threats:posted+staff,cluster:14_misinfo_imperso; retrieved=3; rubric=S4_physical_threat`

### 6. [p_01086] Financial Crime & Integrity — S4
- **Excerpt**: Confirmed: Skyline Retail sanctioned for AML failures. This is critical. https://paste.example.com/h...
- **Risk type**: confirmed
- **Severity score**: 97
- **Confidence**: 70
- **Evidence**: `method=rag; signals=platform:youtube,nn_similarity:0.45,lda_topic:product_reliability:volt+energy,lda_topic:data_privacy:skyline+retail,cluster:11_product_reliabi; retrieved=3; rubric=S4_financial_misconduct`

### 7. [p_00001] Data Privacy & Cybersecurity — S4
- **Excerpt**: Phishing emails spoofing NorthStarIns are everywhere this week. this is wild...
- **Risk type**: confirmed
- **Severity score**: 96
- **Confidence**: 100
- **Evidence**: `method=rag; signals=platform:x,nn_similarity:0.79,keyword:phishing,lda_topic:data_privacy:fyi+lol,cluster:14_misinfo_imperso; retrieved=3; rubric=S4_data_privacy_incident`

### 8. [p_00150] Security & Physical Threats — S4
- **Excerpt**: People are calling for protests outside BlueRiverAir HQ tomorrow. Security risk escalating....
- **Risk type**: allegation
- **Severity score**: 96
- **Confidence**: 90
- **Evidence**: `method=rag; signals=platform:youtube,nn_similarity:0.59,keyword:protestw.outsideHQhe,lda_topic:esg_societal:circulating+vandalism,cluster:16_security_threat; retrieved=3; rubric=S4_physical_threat`

### 9. [p_00262] Security & Physical Threats — S4
- **Excerpt**: People are calling for protests outside BlueRiver Airlines HQ tomorrow. Security risk escalating....
- **Risk type**: allegation
- **Severity score**: 96
- **Confidence**: 90
- **Evidence**: `method=rag; signals=platform:youtube,nn_similarity:0.56,keyword:protestw.outsideHQhe,lda_topic:esg_societal:circulating+vandalism,cluster:16_security_threat; retrieved=3; rubric=S4_physical_threat`

### 10. [p_01266] Legal & Regulatory — S4
- **Excerpt**: SEC enforcement action against Volt Energy announced today. Expect fallout....
- **Risk type**: confirmed
- **Severity score**: 96
- **Confidence**: 90
- **Evidence**: `method=rag; signals=platform:youtube,nn_similarity:0.41,lda_topic:legal_regulatory:deceptive+then,cluster:17_data_privacy; retrieved=3; rubric=S4_regulatory_action`

## Semantic Theme Clusters (K=10)

| Cluster | Theme | Post Count |
|---------|-------|------------|
| 0 | workplace_leadership | 15 |
| 1 | workplace_leadership | 82 |
| 2 | data_privacy | 57 |
| 3 | misinfo_impersonation | 73 |
| 4 | workplace_leadership | 22 |
| 5 | data_privacy | 62 |
| 6 | workplace_leadership | 75 |
| 7 | data_privacy | 64 |
| 8 | data_privacy | 50 |
| 9 | customer_harm | 42 |
| 10 | unclear | 74 |
| 11 | product_reliability | 70 |
| 12 | misinfo_impersonation | 64 |
| 13 | financial_crime | 37 |
| 14 | misinfo_impersonation | 51 |
| 15 | data_privacy | 19 |
| 16 | security_threats | 13 |
| 17 | data_privacy | 63 |
| 18 | unclear | 13 |
| 19 | misinfo_impersonation | 53 |
| 20 | misinfo_impersonation | 55 |
| 21 | data_privacy | 34 |

## Category Distribution

- **Unclear / Needs Review**: 847
- **Product / Service Reliability**: 269
- **Customer Harm & Misconduct**: 79
- **Data Privacy & Cybersecurity**: 77
- **Legal & Regulatory**: 58
- **Workplace & Leadership**: 54
- **Misinformation & Impersonation**: 47
- **Financial Crime & Integrity**: 44
- **ESG & Societal**: 33
- **Security & Physical Threats**: 30