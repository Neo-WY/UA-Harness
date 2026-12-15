"""Task accuracy, calibration, Brier score, and selective risk."""
def evaluate(distributions, labels, bins=10):
    if not distributions or len(distributions)!=len(labels) or bins<1:
        raise ValueError("Need aligned nonempty predictions and labels")
    rows, brier = [], 0.0
    for dist,label in zip(distributions, labels):
        if not dist or any(not 0<=p<=1 for p in dist.values()) or abs(sum(dist.values())-1)>1e-6:
            raise ValueError("Invalid probability distribution")
        answer = max(dist,key=dist.get)
        rows.append((dist[answer],int(answer==label)))
        brier += sum((dist.get(k,0)-int(k==label))**2 for k in dist.keys()|{label})
    ece = 0.0
    for b in range(bins):
        group = [r for r in rows if min(int(r[0]*bins),bins-1)==b]
        if group: ece += abs(sum(c-a for c,a in group))/len(rows)
    # Stable ties preserve input order; never rank using ground-truth correctness.
    ordered = sorted(rows, key=lambda row: row[0], reverse=True)
    curve = [{"coverage":i/len(rows),"risk":1-sum(a for _,a in ordered[:i])/i} for i in range(1,len(rows)+1)]
    return {"accuracy":sum(a for _,a in rows)/len(rows),"ece":ece,"brier":brier/len(rows),"risk_coverage":curve}
